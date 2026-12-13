"""patch7: the body rests on the table (contact + friction) instead of having its base pinned.
poke_sim.simulate_poke(..., floor_mu=None): None keeps the pinned base; a number puts a ground plane under the body with that friction.
physid: sim setting 'fl' (table friction; < 0 = pinned base, the old behaviour and old cache names)."""
import re, hashlib

def sub(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:70])
    return s.replace(a, b)

s = open("poke_sim.py").read()
s = sub(s, "gravity=9.81, device=\"cpu\", keep=None, rod_shape=\"sphere\", rod_length=0.19, verbose=False, tet_scale=None):",
        "gravity=9.81, device=\"cpu\", keep=None, rod_shape=\"sphere\", rod_length=0.19, verbose=False, tet_scale=None, floor_mu=None):")
s = sub(s, "    b.color()\n    model = b.finalize(device=device)\n    model.soft_contact_ke = contact_ke; model.soft_contact_kd = 0.0; model.soft_contact_mu = friction\n"
           "    model.shape_material_ke.fill_(contact_ke); model.shape_material_kd.fill_(0.0); model.shape_material_mu.fill_(friction)\n",
        "    ground = None\n"
        "    if floor_mu is not None:                                        # table under the body: it can press and rub, not pull\n"
        "        ground = b.add_ground_plane(height=-particle_radius, cfg=newton.ModelBuilder.ShapeConfig(mu=floor_mu))\n"
        "    b.color()\n    model = b.finalize(device=device)\n    model.soft_contact_ke = contact_ke; model.soft_contact_kd = 0.0; model.soft_contact_mu = friction\n"
        "    model.shape_material_ke.fill_(contact_ke); model.shape_material_kd.fill_(0.0); model.shape_material_mu.fill_(friction)\n"
        "    if ground is not None:                                          # VBD uses sqrt(soft_contact_mu * shape mu) per shape\n"
        "        model.soft_contact_mu = 1.0; smu = model.shape_material_mu.numpy(); smu[:] = friction**2; smu[ground] = floor_mu**2\n"
        "        model.shape_material_mu.assign(smu)\n")
s = sub(s, "rigid_body_particle_contact_buffer_size=2048)", "rigid_body_particle_contact_buffer_size=2048 if floor_mu is None else 16384)")
s = sub(s, "        other = free & ~near\n", "        other = free & ~near & ((x[:, 2] > 0.003) if floor_mu is not None else True)\n")
open("poke_sim.py", "w").write(s)

p = open("physid.py").read()
p = sub(p, "DEFAULT_SIM = dict(nu=0.1, mu=0.5, delta=0.0, skin=1.0, rho=1.0)", "DEFAULT_SIM = dict(nu=0.1, mu=0.5, delta=0.0, skin=1.0, rho=1.0, fl=-1.0)")
p = sub(p, "             skin=[1.0, 3.0, 10.0, 30.0], rho=[1.0, 3.0])", "             skin=[1.0, 3.0, 10.0, 30.0], rho=[1.0, 3.0], fl=[0.1, 0.2, 0.3, 0.5])")
p = sub(p, "                         friction=sp[\"mu\"], device=device, rod_shape=\"cylinder\", keep=surf, tet_scale=ts)",
        "                         friction=sp[\"mu\"], device=device, rod_shape=\"cylinder\", keep=surf, tet_scale=ts,\n"
        "                         floor_mu=(sp[\"fl\"] if sp.get(\"fl\", -1.0) >= 0 else None))")
p = sub(p, "        return \"nu%g_mu%g_d%g_s%g_r%g\" % (sp[\"nu\"], sp[\"mu\"], 1e3 * sp[\"delta\"], sp[\"skin\"], sp[\"rho\"])",
        "        return \"nu%g_mu%g_d%g_s%g_r%g\" % (sp[\"nu\"], sp[\"mu\"], 1e3 * sp[\"delta\"], sp[\"skin\"], sp[\"rho\"]) + (\"_f%g\" % sp[\"fl\"] if sp.get(\"fl\", -1.0) >= 0 else \"\")")
p = sub(p, "                    jobs[self.path(sp, p)] = (self.V, self.T, self.fixed, self.rho0,",
        "                    jobs[self.path(sp, p)] = (self.V, self.T, self.fixed if sp.get(\"fl\", -1.0) < 0 else np.zeros(len(self.V), bool), self.rho0,")
open("physid.py", "w").write(p)
for f in ("poke_sim.py", "physid.py"):
    print(f, hashlib.md5(open(f, "rb").read()).hexdigest())
