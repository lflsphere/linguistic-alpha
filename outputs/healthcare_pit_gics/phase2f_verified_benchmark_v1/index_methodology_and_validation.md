# Verified-constituent Healthcare benchmark

Validated as a coverage-limited research proxy on 4,147 trading dates. Its name is healthcare_pit_verified_constituents. Phase 2E independently classified historical membership and supplied the 7,214 unresolved keys, all explicitly excluded. Effective dates are inclusive. Phase 2E recovered zero additional sector 35 observations. This script independently revalidates the Phase 1 eligible basket and re-aggregates its returns from security-level CRSP observations. The two saved comparison series are sp500_sprtrn and healthcare_legacy_static.

Current-session S&P 500 membership determines eligibility. Each included PERMNO uses its exact previous market session cap, even on the first eligible day, and its own share-class capitalization. All 28 confirmed constituent-days missing a cap or usable return remain visible and are excluded from the weight denominator. After 2024 use CIZ DlyRet as observed, without appending DelRet a second time. Through 2024 compound actual legacy delisting records with RET when both are available, use the observed DLRET alone when applicable, and leave true terminal rows with missing DLRET unavailable. Active-state records are excluded from terminal handling. No stake is imputed, and this research proxy does not assign future terminal proceeds to a security already outside the date-effective membership. The 2024 CIZ shard provides the exact prior session for the January 2025 handoff.

The CAR bridge independently replays raw stock-session support and Option 1 targets. It replaces the benchmark only. Legacy retains the observed-session threshold and the frozen delisting truncation; CIZ requires all observations. Event Day 0, prediction time, label maturity, phase-vintage and financial controls (including Early CAR) are inherited from Phase 2C. The legacy return series and 1,041 archived legacy test labels were reconciled separately. No Phase 1, 2C or 2E file is altered.

| Comparison | Days | Mean abs. bp | Max abs. bp |
| --- | --- | --- | --- |
| healthcare_pit_verified_constituents vs healthcare_legacy_static | 4147 | 2.955 | 82.009 |
| healthcare_pit_verified_constituents vs sp500_sprtrn | 4147 | 47.189 | 517.838 |
| healthcare_legacy_static vs sp500_sprtrn | 4147 | 46.292 | 509.223 |

The preserved Phase 2E all-unknown-inclusion weight scenario has a median near 2.25%; complete valuation is unavailable on 71 days. Unknown securities are left unclassified. A fully validated historical sector index remains blocked. Adjustment diagnostics isolating weights, dated links, industry switches and terminal handling are in the linked Phase 2E coverage table. The fixed numerical gate here permits only the explicitly limited proxy. All analytical CSVs use decimal returns and signed differences in basis points where named.

Sources are listed in the [Phase 2E methodology](../healthcare_benchmark_audit_v1/legacy_vs_pit_methodology.md). The executable lineage is [healthcare_phase2f_benchmark.py](../../../scripts/healthcare_phase2f_benchmark.py). The row-level index and label files remain local.
