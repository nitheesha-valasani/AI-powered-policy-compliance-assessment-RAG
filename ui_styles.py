"""Modern custom CSS theme and visual helper components for Streamlit."""

CUSTOM_CSS = """
<style>
    /* Global layout polish */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0d9488 100%);
        color: #f8fafc;
        padding: 1.65rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-eyebrow {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #99f6e4;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.45rem 0;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        line-height: 1.45;
        color: #e2e8f0;
        margin: 0;
        max-width: 780px;
    }

    /* KPI metric cards */
    .kpi-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.75;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        margin-top: 0.18rem;
    }

    /* Verdict banner */
    .verdict-card {
        border-radius: 14px;
        padding: 1.2rem 1.45rem;
        margin: 0.6rem 0 1rem 0;
        border-left: 6px solid;
    }
    .verdict-compliant {
        background: rgba(16, 185, 129, 0.10);
        border-color: #10b981;
    }
    .verdict-non-compliant {
        background: rgba(239, 68, 68, 0.10);
        border-color: #ef4444;
    }
    .verdict-needs-review {
        background: rgba(245, 158, 11, 0.12);
        border-color: #f59e0b;
    }
    .verdict-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700;
        opacity: 0.78;
    }
    .verdict-title {
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 0.1rem;
    }

    /* Evidence meter */
    .evidence-card {
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        background: rgba(148, 163, 184, 0.06);
    }
    .evidence-bar-bg {
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.25);
        overflow: hidden;
        margin: 0.5rem 0 0.55rem 0;
    }
    .evidence-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .evidence-disclaimer {
        font-size: 0.80rem;
        opacity: 0.78;
        font-style: italic;
        margin-top: 0.3rem;
    }

    /* Reference citation cards */
    .ref-card {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        background: rgba(255, 255, 255, 0.02);
    }
    .ref-header {
        font-size: 0.84rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
    .ref-quote {
        font-size: 0.9rem;
        line-height: 1.48;
        padding: 0.55rem 0.75rem;
        border-left: 3px solid #3b82f6;
        background: rgba(59, 130, 246, 0.06);
        border-radius: 6px;
        margin: 0.35rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-verified {
        background: rgba(16, 185, 129, 0.18);
        color: #059669;
    }
    .badge-unverified {
        background: rgba(245, 158, 11, 0.2);
        color: #b45309;
    }
</style>
"""


def get_verdict_style(status_value: str) -> tuple[str, str]:
    """Return (css_class, icon) for a compliance status label."""
    if status_value == "Compliant":
        return "verdict-compliant", "✅"
    if status_value == "Non-Compliant":
        return "verdict-non-compliant", "❌"
    return "verdict-needs-review", "⚠️"


def get_evidence_color(level_value: str) -> str:
    """Return bar fill hex color for an evidence strength level."""
    if level_value == "Strong":
        return "#10b981"
    if level_value == "Moderate":
        return "#f59e0b"
    return "#ef4444"
