// Split/snap rules of the cube on one CPU MuJoCo model. See the docstring of cube_model.py for the idea.
// Compiled on first use and called through ctypes by cube_model.Cube, which mirrors `Rules` field by field.
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

struct Rules {
  // where things are in the model
  int body, core, slab[6], qadr[6], vadr[6], sticker[54], slab_sticker[6][21];
  // logic tables: facelets of each layer, facelet permutation of a clockwise quarter turn
  int in_layer[6][21], quarter[6][54];
  double normal[6][3], color[6][3], parked[3];
  // configuration
  double half, layer, breakaway, breakaway_s, snap_angle, snap_speed, rejoin_s;
  // state
  int active;         // turning face, -1 if aligned
  int pushed, quiet;  // consecutive steps above breakaway / at rest without a push
  int turned;         // clockwise quarters of the turn that just completed
  uint8_t state[54];
};

static void paint(mjModel* m, int geom, const double* color, float alpha) {
  float* rgba = m->geom_rgba + 4 * geom;
  if (color)
    for (int i = 0; i < 3; i++) rgba[i] = static_cast<float>(color[i]);
  rgba[3] = alpha;
}

extern "C" {

int rules_size() { return sizeof(Rules); }

// One solid box again. `d` may be null.
void rules_join(Rules* r, mjModel* m, mjData* d) {
  for (int i = 0; i < 3; i++) {
    m->geom_pos[3 * r->core + i] = 0;
    m->geom_size[3 * r->core + i] = r->half;
  }
  for (int i = 0; i < 54; i++) paint(m, r->sticker[i], r->color[r->state[i]], 1);
  for (int k = 0; k < 6; k++) {
    mju_copy3(m->geom_pos + 3 * r->slab[k], r->parked);
    paint(m, r->slab[k], nullptr, 0);
    for (int g : r->slab_sticker[k]) paint(m, g, nullptr, 0);
    m->qpos_spring[r->qadr[k]] = 0;
    if (d) d->qpos[r->qadr[k]] = d->qvel[r->vadr[k]] = 0;
  }
  r->active = -1;
  r->pushed = r->quiet = 0;
}

// Free layer k on its hinge; the core box shrinks to the other two layers.
void rules_split(Rules* r, mjModel* m, mjData* d, int k) {
  rules_join(r, m, d);
  r->active = k;
  for (int i = 0; i < 3; i++) {
    double n = r->normal[k][i];
    m->geom_pos[3 * r->core + i] = -r->layer * n;
    m->geom_size[3 * r->core + i] = n != 0 ? 2 * r->layer : r->half;
    m->geom_pos[3 * r->slab[k] + i] = 2 * r->layer * n;
  }
  paint(m, r->slab[k], nullptr, 1);
  for (int j = 0; j < 21; j++) {
    int facelet = r->in_layer[k][j];
    paint(m, r->sticker[facelet], nullptr, 0);
    paint(m, r->slab_sticker[k][j], r->color[r->state[facelet]], 1);
  }
}

// Contact torque on each layer about its own face axis (Nm). When split, only the turning layer is reported.
void rules_layer_torque(const Rules* r, const mjModel* m, const mjData* d, double out[6]) {
  std::fill(out, out + 6, 0.0);
  const int moving = r->active < 0 ? -1 : r->slab[r->active];
  auto on_cube = [&](int g) { return g == r->core || (moving >= 0 && g == moving); };
  for (int c = 0; c < d->ncon; c++) {
    const mjContact& con = d->contact[c];
    const bool second = on_cube(con.geom[1]);
    if (!second && !on_cube(con.geom[0])) continue;
    if (moving >= 0 && con.geom[second] != moving) continue;
    mjtNum wrench[6], world[3], force[3], offset[3], arm[3], torque[3];
    mj_contactForce(m, d, c, wrench);             // zero for inactive contacts; acts on geom[1]
    mju_mulMatTVec3(world, con.frame, wrench);    // contact frame -> world
    if (!second) mju_scl3(world, world, -1);
    mju_mulMatTVec3(force, d->xmat + 9 * r->body, world);  // world -> cube frame
    mju_sub3(offset, con.pos, d->xpos + 3 * r->body);
    mju_mulMatTVec3(arm, d->xmat + 9 * r->body, offset);
    mju_cross(torque, arm, force);
    if (moving >= 0) {
      out[r->active] += mju_dot3(torque, r->normal[r->active]);
    } else {
      for (int k = 0; k < 6; k++)
        if (mju_dot3(arm, r->normal[k]) > r->layer) out[k] += mju_dot3(torque, r->normal[k]);
    }
  }
}

// Apply the rules after one mj_step. Returns the face whose turn just completed (quarters in `turned`), else -1.
int rules_update(Rules* r, mjModel* m, mjData* d) {
  const double dt = m->opt.timestep;
  double torque[6];
  if (r->active < 0) {
    rules_layer_torque(r, m, d, torque);
    int k = 0;
    for (int i = 1; i < 6; i++)
      if (std::abs(torque[i]) > std::abs(torque[k])) k = i;
    r->pushed = std::abs(torque[k]) > r->breakaway ? r->pushed + 1 : 0;
    if (r->pushed * dt >= r->breakaway_s) rules_split(r, m, d, k);  // a tap is not enough
    return -1;
  }
  const int k = r->active;
  const double q = d->qpos[r->qadr[k]], v = d->qvel[r->vadr[k]];
  const int quarters = static_cast<int>(std::nearbyint(q / (mjPI / 2)));
  const double detent = quarters * mjPI / 2;
  m->qpos_spring[r->qadr[k]] = detent;
  if (std::abs(q - detent) > r->snap_angle || std::abs(v) > r->snap_speed) {
    r->quiet = 0;
    return -1;
  }
  if (quarters == 0) {  // not turned: rejoin only once the push has been over for a while
    rules_layer_torque(r, m, d, torque);
    r->quiet = std::abs(torque[k]) > 0.1 * r->breakaway ? 0 : r->quiet + 1;
    if (r->quiet * dt > r->rejoin_s) rules_join(r, m, d);
    return -1;
  }
  r->turned = -quarters;
  for (int i = ((-quarters % 4) + 4) % 4; i > 0; i--) {
    uint8_t old[54];
    std::memcpy(old, r->state, 54);
    for (int s = 0; s < 54; s++) r->state[s] = old[r->quarter[k][s]];
  }
  rules_join(r, m, d);
  return k;
}

// Up to n physics steps with the rules. Stops early when a turn completes, so the caller sees each one.
// Returns the number of steps done; `face` is the completed turn's face, or -1.
int rules_step(Rules* r, mjModel* m, mjData* d, int n, int* face) {
  *face = -1;
  for (int i = 0; i < n; i++) {
    mj_step(m, d);
    *face = rules_update(r, m, d);
    if (*face >= 0) return i + 1;
  }
  return n;
}
}
