import numpy as np
import pytest

from fast_twin import predicates as P


def _place(sim, name, xyz):
    e = sim.registry.get(name)
    a = e["qpos_adr"]
    sim.data.qpos[a:a + 3] = xyz
    sim.data.qvel[e["dof_adr"]:e["dof_adr"] + 6] = 0
    sim._wake()


def test_parse_roundtrip():
    p = P.parse("before(in(mango, basket), in(kiwi, basket))")
    assert p == ("before", ("in", "mango", "basket"), ("in", "kiwi", "basket"))
    assert P.to_str(p) == "before(in(mango, basket), in(kiwi, basket))"
    assert P.parse(("lifted", "apple", 5)) == ("lifted", "apple", 5)


def test_in_basket_positive_negative(sim):
    sim.reset(seed=1, options={"target": "apple"})
    assert not sim.evaluate(["in(apple, basket)"])["all"]
    b = sim.get_object_states()["basket"]["pos"]
    _place(sim, "apple", b + [0, 0, 0.04])
    sim.step(40)
    r = sim.evaluate(["in(apple, basket)", "not_grasped(apple)", "on(apple, plate)"])
    assert r["results"]["in(apple, basket)"] and r["results"]["not_grasped(apple)"]
    assert not r["results"]["on(apple, plate)"]
    assert sim.task_success()["success"]


def test_on_plate_initially(sim):
    sim.reset(seed=1, options={"target": "mango"})
    r = sim.evaluate([("on", "mango", "plate"), ("on", "mango", "table"), ("upright", "basket")])
    assert r["results"]["on(mango, plate)"]
    assert not r["results"]["on(mango, table)"]
    assert r["results"]["upright(basket)"]


def test_lifted_near_sides(sim):
    sim.reset(seed=1, options={"target": "apple"})
    assert not sim.evaluate([("lifted", "apple", 3)])["all"]
    p = sim.get_object_states()["apple"]["pos"]
    _place(sim, "apple", p + [0, 0, 0.10])
    assert sim.evaluate([("lifted", "apple", 3)])["all"]     # evaluated before it falls
    r = sim.evaluate([("near", "plate", "basket", 0.05), ("near", "plate", "basket", 2.0)])
    assert list(r["results"].values()) == [False, True]
    yp = sim._to_base(sim.data.xipos[sim.registry.get("plate")["body"]])[1]
    yb = sim._to_base(sim.data.xipos[sim.registry.get("basket")["body"]])[1]
    lo = sim.evaluate([("left_of", "plate", "basket"), ("right_of", "plate", "basket")])["results"]
    assert lo["left_of(plate, basket)"] == (yp > yb) and lo["right_of(plate, basket)"] == (yp < yb)


def test_gripper_empty_and_grasped(sim):
    sim.reset(seed=1)
    r = sim.evaluate([("gripper_empty", "left"), ("gripper_empty", "right")])
    assert r["all"]
    assert not sim.evaluate([("grasped", sim.task_vars["target"])])["all"]


def test_before_order_events(sim):
    sim.reset(seed=1, options={"target": "apple"})
    sim.track("before(lifted(apple, 3), in(apple, basket))")
    p = sim.get_object_states()["apple"]["pos"]
    _place(sim, "apple", p + [0, 0, 0.6])
    sim.step(7)                    # >= events.stable_ticks (5) while lifted
    b = sim.get_object_states()["basket"]["pos"]
    _place(sim, "apple", b + [0, 0, 0.04])
    sim.step(40)
    ok = sim.evaluate(["before(lifted(apple, 3), in(apple, basket))",
                       "before(in(apple, basket), lifted(apple, 3))"])["results"]
    assert list(ok.values()) == [True, False]


def test_unknown_object_raises(sim):
    with pytest.raises(KeyError):
        sim.evaluate(["in(banana, basket)"])
