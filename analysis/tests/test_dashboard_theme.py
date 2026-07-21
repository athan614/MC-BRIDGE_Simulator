"""Tests for dashboard CSS and HTML component contracts."""

from analysis.dashboard.theme import dashboard_css, hero_html


def test_hero_theme_includes_subtle_orbit_animation_with_reduced_motion_fallback() -> None:
    css = dashboard_css()
    html = hero_html(
        [],
        signal={"state": "active", "label": "Run active", "detail": "pipeline live for 12s"},
        vitals=[
            {"label": "Stage", "value": "02", "detail": "Running", "tone": "info"},
            {"label": "Health", "value": "Normal", "detail": "Workspace healthy", "tone": "ok"},
            {"label": "Outputs", "value": "Fresh", "detail": "1m ago", "tone": "info"},
        ],
    )

    assert "@keyframes mcvdOrbitSpin" in css
    assert ".mcvd-orbit-track" in css
    assert ".mcvd-orbit-satellite-face" in css
    assert ".mcvd-orbit-tooltip" in css
    assert ".mcvd-orbit-center" in css
    assert ".mcvd-orbit-satellite" in css
    assert ".mcvd-worker-grid" in css
    assert ".mcvd-worker-summary" in css
    assert ".mcvd-worker-assignment" in css
    assert "repeat(auto-fit, minmax(260px, 1fr))" in css
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert 'class="mcvd-orbit-track"' in html
    assert 'class="mcvd-orbit-center is-active"' in html
    assert 'class="mcvd-orbit-vitals"' in html
    assert 'class="mcvd-orbit-satellite-face"' in html
    assert 'data-state="active"' in html
    assert "Run active" in html
    assert "Health" in html
    assert "Stage" in html
    assert html.count('class="mcvd-orbit-track"') == 3
