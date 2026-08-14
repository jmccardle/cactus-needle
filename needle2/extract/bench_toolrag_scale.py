"""Does the contrastive retriever still work at 100 tools? At 1000?

The 97.5% top-1 in REVERSE_ENGINEERING_REPORT §14.5 is over a 10-tool inventory, which is
the size the shipped engine is built for. A CUDA deployment has no reason to stop there --
the index is (N, 128) f32 and cosine over it is nothing next to a decode step -- so the
question is accuracy, not throughput.

Ground truth stays the 200 real queries over the 10 real domains. Everything added is a
distractor that is *never* the right answer, in two flavours, because the two bracket what
a real catalogue looks like:

  broad    -- plausible tools from unrelated categories. Easy: a large catalogue that is
              genuinely diverse behaves like this.
  sibling  -- other operations on the same ten domains (cancel_timer, list_timers,
              extend_timer next to set_timer). Hard, and the honest case: real catalogues
              at scale are dense with near-neighbours of each other.

Siblings are deliberately *different operations*, never synonyms of the target, so the
ground truth stays well defined.
"""
import json
import pathlib

import numpy as np

import tools_spec2 as ts
from toolrag import ToolEmbedder

REAL = ts.tools_for_prompt()
REAL_NAMES = [t["name"] for t in REAL]

# Other operations on the ten real domains. Never the correct answer for a query that
# asks to *set* something, but embedded in the same region of the space.
SIBLING_OPS = [
    ("cancel_{}", "Cancel a previously issued {} request."),
    ("list_{}", "List every {} entry currently recorded."),
    ("undo_{}", "Revert the most recent {} change."),
    ("describe_{}", "Explain what the {} operation does and which arguments it takes."),
    ("schedule_{}_later", "Queue a {} change to happen at a future time."),
    ("audit_{}", "Return the change history for {} over a date range."),
    ("export_{}", "Write the current {} configuration out to a file."),
    ("lock_{}", "Prevent further {} changes until unlocked."),
    ("validate_{}", "Check a proposed {} change without applying it."),
    ("diff_{}", "Compare two {} configurations and report what differs."),
    ("import_{}", "Load a {} configuration from a file, replacing the current one."),
    ("share_{}", "Grant another account read access to {}."),
    ("notify_on_{}", "Send an alert whenever {} changes."),
    ("simulate_{}", "Predict the effect of a {} change without committing it."),
    ("rollback_{}", "Restore {} to a named earlier revision."),
    ("quota_for_{}", "Report how much of the {} allowance remains."),
]

CATEGORIES = [
    ('invoice', 'billing'),
    ('playlist', 'music'),
    ('firewall_rule', 'networking'),
    ('dns_record', 'networking'),
    ('git_branch', 'source control'),
    ('k8s_pod', 'cluster'),
    ('recipe', 'cooking'),
    ('workout', 'fitness'),
    ('flight', 'travel'),
    ('hotel_booking', 'travel'),
    ('stock_order', 'trading'),
    ('bank_transfer', 'banking'),
    ('insurance_claim', 'insurance'),
    ('support_ticket', 'helpdesk'),
    ('calendar_invite', 'scheduling'),
    ('email_draft', 'mail'),
    ('sms_campaign', 'marketing'),
    ('ad_budget', 'advertising'),
    ('crop_schedule', 'agriculture'),
    ('kiln_program', 'ceramics'),
    ('aquarium_ph', 'aquaria'),
    ('telescope_target', 'astronomy'),
    ('midi_patch', 'audio'),
    ('subtitle_track', 'video'),
    ('print_job', 'printing'),
    ('cnc_toolpath', 'machining'),
    ('solar_inverter', 'energy'),
    ('ev_charge', 'energy'),
    ('warehouse_bin', 'logistics'),
    ('customs_form', 'shipping'),
    ('lab_sample', 'laboratory'),
    ('clinical_dose', 'medicine'),
    ('court_filing', 'legal'),
    ('lease_term', 'property'),
    ('payroll_run', 'hr'),
    ('shift_roster', 'staffing'),
    ('exam_grade', 'education'),
    ('library_loan', 'library'),
    ('museum_tour', 'culture'),
    ('parking_permit', 'municipal'),
    ('vpn_tunnel', 'networking'),
    ('ssl_cert', 'security'),
    ('api_key', 'security'),
    ('backup_snapshot', 'storage'),
    ('disk_volume', 'storage'),
    ('log_stream', 'observability'),
    ('alert_rule', 'observability'),
    ('dashboard_panel', 'analytics'),
    ('ab_experiment', 'analytics'),
    ('feature_flag', 'deployment'),
    ('release_tag', 'deployment'),
    ('container_image', 'registry'),
    ('cron_schedule', 'automation'),
    ('webhook_endpoint', 'integration'),
    ('oauth_scope', 'identity'),
    ('user_group', 'identity'),
    ('password_policy', 'identity'),
    ('audit_log', 'compliance'),
    ('retention_rule', 'compliance'),
    ('gdpr_request', 'compliance'),
    ('tax_rate', 'finance'),
    ('budget_line', 'finance'),
    ('purchase_order', 'procurement'),
    ('vendor_contract', 'procurement'),
    ('inventory_count', 'retail'),
    ('price_tier', 'retail'),
    ('discount_code', 'retail'),
    ('loyalty_points', 'retail'),
    ('refund_request', 'retail'),
    ('delivery_slot', 'delivery'),
    ('courier_route', 'delivery'),
    ('fuel_log', 'fleet'),
    ('vehicle_service', 'fleet'),
    ('toll_account', 'fleet'),
    ('drone_mission', 'aerial'),
    ('satellite_pass', 'aerial'),
    ('weather_alert', 'meteorology'),
    ('tide_table', 'marine'),
    ('buoy_reading', 'marine'),
    ('seismic_event', 'geology'),
    ('well_pressure', 'drilling'),
    ('pipeline_valve', 'utilities'),
    ('water_meter', 'utilities'),
    ('gas_reading', 'utilities'),
    ('streetlight', 'municipal'),
    ('waste_pickup', 'municipal'),
    ('zoning_permit', 'municipal'),
    ('voter_roll', 'civic'),
    ('census_tract', 'civic'),
    ('patient_intake', 'clinical'),
    ('prescription', 'clinical'),
    ('lab_result', 'clinical'),
    ('vaccine_lot', 'clinical'),
    ('bed_assignment', 'hospital'),
    ('triage_score', 'hospital'),
    ('therapy_session', 'care'),
    ('meal_plan', 'nutrition'),
    ('allergy_record', 'nutrition'),
    ('sleep_log', 'wellness'),
    ('meditation_streak', 'wellness'),
    ('habit_goal', 'wellness'),
    ('chess_game', 'games'),
    ('match_lobby', 'games'),
    ('leaderboard', 'games'),
    ('achievement', 'games'),
    ('mod_package', 'games'),
    ('render_farm', 'graphics'),
    ('shader_variant', 'graphics'),
    ('texture_atlas', 'graphics'),
    ('mocap_take', 'animation'),
    ('storyboard_panel', 'film'),
    ('shot_list', 'film'),
    ('call_sheet', 'film'),
    ('ticket_seat', 'events'),
    ('venue_booking', 'events'),
    ('guest_list', 'events'),
    ('catering_order', 'events'),
    ('band_setlist', 'music'),
    ('rehearsal_slot', 'music'),
    ('instrument_rental', 'music'),
    ('score_part', 'music'),
    ('seed_batch', 'agriculture'),
    ('irrigation_zone', 'agriculture'),
    ('livestock_tag', 'agriculture'),
    ('beehive_check', 'apiary'),
    ('soil_test', 'agriculture'),
    ('orchard_yield', 'agriculture'),
]
BROAD_OPS = [
    ("create_{}", "Create a new {} record with the supplied fields."),
    ("update_{}", "Change fields on an existing {} record in the {} system."),
    ("delete_{}", "Remove a {} record permanently."),
    ("search_{}", "Find {} records matching a text query."),
    ("approve_{}", "Mark a pending {} as approved."),
    ("archive_{}", "Move a {} out of the active set without deleting it."),
]


def _tool(name, desc):
    return {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": {
                "target": {"type": "string", "description": "Which record to act on."},
                "value": {"type": "string", "description": "The value to apply."}},
                "required": ["target"]}}


def siblings():
    out = []
    for d in REAL_NAMES:
        base = d.replace("_", " ")
        for fmt, desc in SIBLING_OPS:
            out.append(_tool(fmt.format(d), desc.format(base)))
    return out


def broad(n):
    out = []
    for noun, area in CATEGORIES:
        for fmt, desc in BROAD_OPS:
            out.append(_tool(fmt.format(noun),
                             desc.replace("{}", noun.replace("_", " "), 1)
                                 .replace("{}", area)))
            if len(out) >= n:
                return out
    return out


def main():
    emb = ToolEmbedder()
    sib, brd = siblings(), broad(10000)
    print(f"distractors: {len(sib)} sibling, {len(brd)} broad", flush=True)

    pool = REAL + sib + brd
    names = [t["name"] for t in pool]
    assert len(names) == len(set(names)), "duplicate tool name"
    print(f"embedding {len(pool)} tools...", flush=True)
    TV = emb.embed_many([json.dumps(t, separators=(",", ":")) for t in pool])

    ex = ts.load_examples()
    print(f"embedding {len(ex)} queries...", flush=True)
    QV = emb.embed_many([q for _d, q, _e in ex])
    gold = np.array([REAL_NAMES.index(d) for d, _q, _e in ex])

    S = QV @ TV.T                                   # (200, |pool|)

    def acc(cols, k):
        """Top-k over the 10 real tools plus `cols` distractor columns."""
        sub = np.concatenate([S[:, :len(REAL)], S[:, cols]], axis=1)
        rank = (sub > sub[np.arange(len(gold)), gold][:, None]).sum(1)
        return (rank < k).mean()

    sib_cols = np.arange(len(REAL), len(REAL) + len(sib))
    brd_cols = np.arange(len(REAL) + len(sib), len(pool))

    print(f"\n{'N tools':>8}{'mix':>18}{'top-1':>9}{'top-3':>9}{'top-5':>9}{'top-10':>9}")
    rows = []
    for label, cols in (("broad only", brd_cols), ("sibling-heavy", sib_cols)):
        for n in sorted({0, 20, 40, 90, 190, 490} & set(range(len(cols)))) + [len(cols)]:
            c = cols[:n]
            N = len(REAL) + n
            r = {"mix": label, "N": N,
                 **{f"top{k}": float(acc(c, k)) for k in (1, 3, 5, 10)}}
            rows.append(r)
            print(f"{N:>8}{label:>18}{r['top1']:>9.1%}{r['top3']:>9.1%}"
                  f"{r['top5']:>9.1%}{r['top10']:>9.1%}")

    # Margin: the gap between the right tool and the best wrong one, over everything.
    gs = S[np.arange(len(gold)), gold]
    wrong = S.copy()
    wrong[np.arange(len(gold)), gold] = -np.inf
    print(f"\nmargin (gold - best distractor), over all {len(pool)} tools:")
    m = gs - wrong.max(1)
    for p in (1, 5, 10, 25, 50):
        print(f"  p{p:<3} {np.percentile(m, p):+.4f}")
    print(f"  mean {m.mean():+.4f}   fraction > 0: {(m > 0).mean():.1%}")

    # Cross-check only. Treats each query's own distractor scores as iid draws and asks
    # what an N-tool catalogue would do. Pooling across queries (the first version of
    # this) is badly wrong -- it compares a query's gold score against *other* queries'
    # distractor scores, and under-predicts the measured curve by 20 points. Even
    # per-query it is pessimistic, because a real catalogue's near-duplicates are
    # correlated with each other rather than being fresh draws. Trust the table above.
    print("\nper-query iid cross-check (the measured table is the result, not this):")
    for N in (10, 100, 1000, 10000):
        p = np.mean([np.mean(wrong[i][np.isfinite(wrong[i])] < gs[i]) ** (N - 1)
                     for i in range(len(gs))])
        print(f"  N={N:>6}: {p:6.1%}")
    out = pathlib.Path(__file__).with_name("toolrag_scale_results.json")
    out.write_text(json.dumps({"n_queries": len(ex), "n_real": len(REAL),
                               "n_sibling": len(sib), "n_broad": len(brd),
                               "rows": rows}, indent=1))
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
