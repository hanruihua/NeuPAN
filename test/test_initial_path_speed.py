"""The reference must advance ref_speed * dt per planning step, whatever the
spacing of the points of a path given to set_initial_path()."""
import numpy as np
import pytest

from neupan.blocks.initial_path import InitialPath


class _Robot:
    kinematics = "diff"
    L = 1.0


def _straight_path(spacing, length=20.0):
    n = int(round(length / spacing)) + 1
    # each point: x, y, yaw, gear (shape (4, 1)), as set_initial_path() expects
    return [np.array([[i * spacing], [0.0], [0.0], [1.0]]) for i in range(n)]


def _reference_length(spacing, ref_speed, dt, T=10):
    ip = InitialPath(T, dt, ref_speed, _Robot(), waypoints=[[0, 0, 0], [20, 0, 0]])
    ip.set_initial_path(_straight_path(spacing))
    state = np.zeros((3, 1))
    vel = np.zeros((2, T))
    _, _, ref_s, _ = ip.generate_nom_ref_state(state, vel, ref_speed)
    return float(ref_s[0, -1] - ref_s[0, 0])


@pytest.mark.parametrize(
    "spacing, ref_speed, dt",
    [
        (0.1, 1.0, 0.3),      # 0.3 / 0.1 = 2.9999999999999996 in floating point
        (0.1016, 1.0, 0.3),   # 2.95 points per step
        (0.15, 1.0, 0.4),     # 2.67 points per step
        (0.1, 1.0, 0.2),      # exact multiple: must keep working
    ],
)
def test_reference_advances_ref_speed_times_dt(spacing, ref_speed, dt):
    T = 10
    got = _reference_length(spacing, ref_speed, dt, T)
    want = ref_speed * dt * T
    assert got == pytest.approx(want, abs=1e-6), f"reference covers {got:.3f} m, expected {want:.3f} m"


def _run(xs, ref_speed=1.0, dt=0.3, T=10):
    ip = InitialPath(T, dt, ref_speed, _Robot(), waypoints=[[0, 0, 0], [20, 0, 0]])
    ip.set_initial_path([np.array([[x], [0.0], [0.0], [1.0]]) for x in xs])
    _, _, ref_s, ref_us = ip.generate_nom_ref_state(np.zeros((3, 1)), np.zeros((2, T)), ref_speed)
    return ref_s[0], ref_us


def test_non_uniform_spacing():
    xs = np.concatenate([[0.0], np.cumsum(np.tile([0.05, 0.4, 0.13], 20))])
    ref_x, _ = _run(xs)
    np.testing.assert_allclose(np.diff(ref_x), 0.3, atol=1e-6)


def test_curved_path_advances_chord_distance():
    # quarter-circle arc of radius 10 m with ~0.05 m point spacing (0.3 / 0.05 truncates to 5 on main)
    radius = 10.0
    angles = np.linspace(0.0, np.pi / 2, 315)
    arc = [
        np.array([[radius * np.sin(a)], [radius * (1.0 - np.cos(a))], [a], [1.0]])
        for a in angles
    ]
    ip = InitialPath(10, 0.3, 1.0, _Robot(), waypoints=[[0, 0, 0], [10, 10, 0]])
    ip.set_initial_path(arc)
    _, _, ref_s, _ = ip.generate_nom_ref_state(np.zeros((3, 1)), np.zeros((2, 10)), 1.0)
    step_chords = np.hypot(*np.diff(ref_s[:2], axis=1))
    np.testing.assert_allclose(step_chords, 0.3, atol=1e-6)
    assert np.all(np.diff(ref_s[2]) > 0.0)


def test_end_of_path_stops_the_reference():
    ref_x, ref_us = _run(np.linspace(0.0, 1.0, 11))
    assert ref_x[-1] == pytest.approx(1.0)
    assert ref_us[-1] == 0.0


def test_step_that_reaches_the_end_keeps_its_speed():
    # 1.0 m path, 0.3 m per step: the fourth step reaches the end, later ones have no speed
    _, ref_us = _run(np.linspace(0.0, 1.0, 11))
    np.testing.assert_allclose(ref_us[:5], [1.0, 1.0, 1.0, 1.0, 0.0])


def test_generated_path_keeps_point_steps():
    # a path generated from waypoints advances one point per step, also across the
    # shorter gap where two waypoint segments meet; also after a given path was used before
    ip = InitialPath(10, 0.3, 1.0, _Robot(), waypoints=[[0, 0, 0], [1, 0, 0]])
    ip.set_initial_path(_straight_path(0.3))
    ip.set_ipath_with_waypoints([np.array([[x], [0.0], [0.0]]) for x in (0.0, 1.0, 5.0)])
    assert not ip.path_is_given
    points = [float(p[0, 0]) for p in ip.cur_curve]
    _, _, ref_s, _ = ip.generate_nom_ref_state(np.zeros((3, 1)), np.zeros((2, 10)), 1.0)
    np.testing.assert_allclose(ref_s[0], points[:11])


def test_crossing_on_a_path_point_does_not_jump_to_the_end():
    # step = 4 * spacing, so every crossing lands on a path point. Rounding must not let
    # both neighbouring segments reject it, which sent the reference to the end of the path
    spacing, ref_speed, dt, T, n = 0.2, 8.0, 0.1, 10, 400
    yaw = -2.953983222054997
    length = spacing * (n - 1)
    path = [
        np.array([[s * length * np.cos(yaw)], [s * length * np.sin(yaw)], [yaw], [1.0]])
        for s in np.linspace(0.0, 1.0, n)
    ]
    ip = InitialPath(T, dt, ref_speed, _Robot(), waypoints=[[0, 0, 0], [1, 0, 0]])
    ip.set_initial_path(path)
    for start in range(n - 4 * T - 1):
        ip.point_index = start
        _, _, ref_s, _ = ip.generate_nom_ref_state(path[start][0:3].copy(), np.zeros((2, T)), ref_speed)
        np.testing.assert_allclose(np.hypot(*np.diff(ref_s[:2], axis=1)), ref_speed * dt, atol=1e-6)


def test_given_path_keeps_the_configured_interval():
    ip = InitialPath(10, 0.1, 1.0, _Robot(), waypoints=[[0, 0, 0], [1, 0, 0]], interval=0.1)
    ip.set_initial_path(_straight_path(0.05))
    assert ip.interval == 0.1
