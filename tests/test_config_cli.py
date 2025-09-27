from gravity_sim.config import Config

def test_load_config(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text("""
solver: barnes_hut
integrator: verlet
dt: 0.01
n_bodies: 50
""")
    cfg = Config.load(str(p))
    assert cfg.n_bodies == 50
