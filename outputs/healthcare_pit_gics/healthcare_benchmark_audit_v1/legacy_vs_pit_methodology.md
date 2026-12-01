# Legacy versus historical Healthcare benchmark | diagnostic audit

## Scope and evidence

The audited security-session keys are the same 2,085,600 membership rows across 4,147 CRSP sessions (2010-01-04 to 2026-06-30) that underlie the Phase 1 coverage table. The Phase 1 reproduction uses inclusive S&P 500 membership, legacy through 2024 and CIZ index 1000500 thereafter, and normalized six-digit GVKEY. Phase 1 requires a unique date-effective LC/LU, P/C link and a usable effective GICS observation. It drops exact duplicate hierarchy combinations and treats competing codes as unknown. Counts reconcile independently for every session. The 2024 membership overlap check compares the exact PERMNO sets on 252 common dates. It finds 0 legacy-only and 0 CIZ-only member-days.

Phase 2E investigates LC/LU/LS links for the exact PERMNO and P/C/J flags with inclusive effective dates, including documented secondary issues. A date-effective, unique PERMCO bridge is acceptable only through a dated CRSP security or exact security-day record, a unique date-valid LC/LU P/C company GVKEY and no contrary credible direct link. LS applies only to its named security. LX is not independent authority to assign a GVKEY. A GICS decision requires a usable sector on the specific date and no disagreement among effective sector codes. Unknown sector, blank sector and competing sector codes do not qualify for sector 35. GICS attributes are never inferred from the adjacent dates, names, industry labels, modern/undated classification or transcripts. Event names are used only to identify securities. Dated names/identifiers are drawn from security history, local CIQ linked issuer or dated event, or exact security-day identifiers; known archival variants outside the effective date appear in reference-only columns. [CCM link definitions](https://www.crsp.org/wp-content/uploads/guides/CRSP_Compustat_Merged_Database_Guide.pdf#page=10) · [GICS effective dates](https://www.crsp.org/wp-content/uploads/ccm_files/GICSHistory.html)

## Construction and controlled comparisons

| Component | Legacy research series | Historical benchmark under review |
| --- | --- | --- |
| Index universe | Dated S&P 500 membership | Same audit universe, with start-of-session membership and corporate-action entitlement to verify |
| Identity and GICS | Static issuer snapshot and any-period CCM match; PERMNO selected once | Dated security or verified dated company bridge and effective GICS 35 on the session |
| Weights | Closing magnitude of same-session price × shares | Exact preceding **market session** CAP for the same PERMNO. No last-observation carry-forward |
| Returns | Legacy DSF RET through 2024; CIZ DlyRet afterward; excludes missing returns and nonpositive or missing caps | Vintage-specific total return. Current audit separately flags missing return, missing cap, exit boundary and delisting treatment |

The archived construction is at experiments/legacy_pipeline/sector_extract.py lines 70–107. The modern continuation is at outputs/healthcare_extended_oos/evaluate.py lines 178–203 and 246–297. The frozen static company adapter is at outputs/healthcare_original_pierre_replication/run_original.py lines 50–74. The company snapshot is used only for the explicitly labeled legacy comparator. A replay of the legacy method on 4,147 common saved dates has maximum absolute error 5.01e-16 in return units. Negative legacy PRC is used in absolute value for capitalization. CRSP shares and CIZ DlyCap are in thousands. CSV capitalization is in USD millions. CIZ uses prior-session DlyCap; positive same-session-of-cap-source DlyPrc × SHROUT provides an explicitly flagged alternative when DlyCap is absent. On jointly observed modern rows, the vendor/derived median ratios are 2025: 1 (163,573 rows), 2026: 1 (78,931 rows). The preceding CIZ session for the opening 2025 date comes from the 2024 CIZ shard. On 635 common 2024 year-end caps, the median absolute relative difference between vintages is 2.22e-16 and the max is 20.076%. Alternate overlapping CIZ rows are recorded for gap forensics; they do not overwrite legacy weights or returns. [CRSP CIZ security-day fields](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf#page=16)

For the legacy return sensitivity, a real DLSTCD record aligns to the first trading session on or after DLSTDT, consistent with the saved extension policy. When available, combine (1+RET)(1+DLRET)−1, or use the observed DLRET alone when the ordinary RET is missing. A real delist with missing DLRET remains unavailable. There are 666 administrative legacy records with code 100 or 150, excluded from delist accounting. The CIZ DlyRet and DlyDelFlg apply as supplied, with no second addition of supplemental DelRet. A CIZ delist-day diagnostic checks the first trading session after the legal delist date, in line with the documented placement, and does not invent an index entitlement rule. Among 252 actual legacy delists within the audited dates and preparatory security universe, 139 have membership on the diagnostic return date and 4 have membership on the previous session only. For the CIZ supplemental sample these counts are 24, 5 and 6. The remaining rows can refer to other dates during or after membership. Exact treatment of the proceeds at the index exit is an open acquisition item. [Legacy active/delisting codes](https://www.crsp.org/wp-content/uploads/DelistCode.html) · [CRSP CIZ delisting placement](https://www.crsp.org/wp-content/uploads/appendix/FlagType_MU.html)

The comparison steps share an observed market-data mask so weights, identity, classification and return convention can be changed separately. Any-period-to-dated mapping here holds the static sector definition and the session membership feed fixed. The next step changes the sector eligibility on this same market support. The return step tests Legacy DLRET where both compared definitions are measurable; the CIZ branch uses the same DlyRet in both columns. There is no concurrent change to the CIZ source in this step. The data-support diagnostic separately reports the impact of restricting the legacy basket to the common observed sample.

| Step | Sessions | Nonzero >1e-8 bp | Signed mean bp | Median abs bp | P99 abs bp | Max abs bp |
| --- | --- | --- | --- | --- | --- | --- |
| Same-day to prior-session weights | 4147 | 4147 | -1.771 | 1.131 | 10.990 | 81.599 |
| Any-period link to dated security/issuer mapping | 4147 | 4147 | 0.011 | 0.502 | 3.172 | 8.354 |
| Static to effective-dated sector | 4147 | 2134 | 0.008 | 0.116 | 11.413 | 39.246 |
| Same-vintage ordinary to audited return | 4147 | 23 | 0.005 | 0.000 | 0.000 | 9.210 |
| Restrict old benchmark to common observed support | 4147 | 4 | 0.007 | 0.000 | 0.000 | 25.218 |

The known-security results are diagnostic on eligible measurable securities. There are 0 fully classified dates and 4120 dates with complete market data for the **confirmed** Healthcare basket. No benchmark production series or CAR labels were generated.

## Source inventory

The calendar and dated membership are distinct inputs. Populated legacy daily stock shards run from 2009 through 2024. Legacy 2025/2026 shards are empty. Main CIZ stock and market coverage runs through 2026-06-30. Internal CIZ comparison availability is per shard, with 2014, 2022 and 2023 absent locally. The model archive supplies the historical frozen static snapshot for replay and exact-date or explicitly reference-only names. It is never used to resolve an effective GICS code. The 625-row extension saved in outputs/healthcare_extended_oos/sector_benchmark_daily.csv spans 2024-01-02 to 2026-06-30; paired replay also uses the native historical parquet. Effective ranges below are ranges of recorded dates, and do not imply continuous PERMNO/GVKEY coverage.

| Source | Rows | Fields used | Observed range of nonmissing date fields |
| --- | --- | --- | --- |
| data/raw/crsp_ccmxpf_lnkhist.parquet | 2,525 | permno, permco, gvkey, linktype, linkprim, linkdt, linkenddt | linkdt 1949-07-01 to 2024-09-30; linkenddt 1962-01-01 to 2026-01-30 |
| data/team_pit/sp500_pit/crsp_ccmxpf_lnkhist.parquet | 1,188 | permno, permco, gvkey, linktype, linkprim, linkdt, linkenddt | linkdt 1949-07-01 to 2026-06-29; linkenddt 1962-01-01 to 2026-04-30 |
| data/raw/comp_co_hgic.parquet | 2,036 | gvkey, gsector, ggroup, gind, gsubind, indfrom, indthru | indfrom 1999-06-30 to 2026-10-06; indthru 1999-06-30 to 2026-10-05 |
| data/team_pit/sp500_pit/comp_co_hgic.parquet | 1,702 | gvkey, gsector, ggroup, gind, gsubind, indfrom, indthru | indfrom 1999-06-30 to 2026-10-06; indthru 1999-06-30 to 2026-10-05 |
| data/team_pit/sp500_pit/crsp_stksecurityinfohist.parquet | 9,424 | permno, permco, secinfostartdt, secinfoenddt, securitybegdt, securityenddt, issuernm, securitynm, ticker, cusip, shareclass, securitysubtype | secinfostartdt 1925-12-31 to 2026-06-29; secinfoenddt 1927-11-17 to 2026-06-30; securitybegdt 1925-12-31 to 2026-06-29; securityenddt 2005-03-24 to 2026-06-30 |
| data/team_pit/sp500_pit/crsp_msp500list_v2.parquet | 1,010 | permno, indno, mbrstartdt, mbrenddt, mbrflg | mbrstartdt 1925-12-31 to 2026-06-29; mbrenddt 2005-03-11 to 2026-06-30 |
| data/raw/crsp_msp500list.parquet | 2,064 | permno, start, ending | start 1925-12-31 to 2024-12-23; ending 1928-08-24 to 2024-12-31 |
| data/raw/crsp_dsi.parquet | 4,279 | date | date 2008-01-02 to 2024-12-31 |
| data/team_pit/sp500_pit/crsp_dsp500_v2.parquet | 5,658 | caldt | caldt 2004-01-02 to 2026-06-30 |
| data/raw/ciq_wrds_gvkey.parquet | 1,795 | companyid, gvkey, startdate, enddate | startdate 1968-04-01 to 2022-02-02; enddate 1970-05-31 to 2022-09-14 |
| data/raw/ciq_company.parquet | 1,779 | companyid, companyname | undated lookup |
| data/team_pit/sp500_pit/ciq_wrds_gvkey.parquet | 1,024 | companyid, gvkey, companyname, startdate, enddate | startdate 1968-04-01 to 2026-04-06; enddate 1980-05-30 to 2023-09-11 |
| data/raw/wrdsapps_ibcrsphist.parquet | 2,442 | permno, ticker, ncusip, sdate, edate | sdate 1976-01-15 to 2025-06-19; edate 1976-04-14 to 2025-12-31 |
| data/team_pit/sp500_pit/wrdsapps_ibcrsphist.parquet | 1,557 | permno, ticker, ncusip, sdate, edate | sdate 1976-01-15 to 2025-11-20; edate 1980-04-16 to 2025-12-31 |
| outputs/healthcare_original_pierre_replication/earnings_health/health_sector_daily.parquet | 4,026 | date, sector_ret | date 2009-01-02 to 2024-12-31 |
| data/raw/crsp_dsedelist.parquet | 1,936 | permno, dlstdt, dlstcd, dlret | dlstdt 1928-07-30 to 2024-12-31 |
| data/team_pit/sp500_pit/crsp_stkdelists.parquet | 346 | permno, delistingdt, delret, delretmisstype, delreasontype | delistingdt 2005-03-24 to 2026-05-06 |
| data/raw/crsp_dsf_2009.parquet | 199,197 | permno, date, ret, prc, shrout | date 2009-01-02 to 2009-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2009.parquet | 186,349 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2009-01-02 to 2009-12-31 |
| data/raw/crsp_dsf_2010.parquet | 197,177 | permno, date, ret, prc, shrout | date 2010-01-04 to 2010-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2010.parquet | 184,884 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2010-01-04 to 2010-12-31 |
| data/raw/crsp_dsf_2011.parquet | 196,238 | permno, date, ret, prc, shrout | date 2011-01-03 to 2011-12-30 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2011.parquet | 184,907 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2011-01-03 to 2011-12-30 |
| data/raw/crsp_dsf_2012.parquet | 193,790 | permno, date, ret, prc, shrout | date 2012-01-03 to 2012-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2012.parquet | 183,573 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2012-01-03 to 2012-12-31 |
| data/raw/crsp_dsf_2013.parquet | 195,820 | permno, date, ret, prc, shrout | date 2013-01-02 to 2013-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2013.parquet | 185,905 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2013-01-02 to 2013-12-31 |
| data/raw/crsp_dsf_2014.parquet | 195,285 | permno, date, ret, prc, shrout | date 2014-01-02 to 2014-12-31 |
| data/raw/crsp_dsf_2015.parquet | 193,797 | permno, date, ret, prc, shrout | date 2015-01-02 to 2015-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2015.parquet | 185,322 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2015-01-02 to 2015-12-31 |
| data/raw/crsp_dsf_2016.parquet | 189,193 | permno, date, ret, prc, shrout | date 2016-01-04 to 2016-12-30 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2016.parquet | 181,900 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2016-01-04 to 2016-12-30 |
| data/raw/crsp_dsf_2017.parquet | 185,670 | permno, date, ret, prc, shrout | date 2017-01-03 to 2017-12-29 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2017.parquet | 178,833 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2017-01-03 to 2017-12-29 |
| data/raw/crsp_dsf_2018.parquet | 183,105 | permno, date, ret, prc, shrout | date 2018-01-02 to 2018-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2018.parquet | 176,751 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2018-01-02 to 2018-12-31 |
| data/raw/crsp_dsf_2019.parquet | 181,046 | permno, date, ret, prc, shrout | date 2019-01-02 to 2019-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2019.parquet | 175,087 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2019-01-02 to 2019-12-31 |
| data/raw/crsp_dsf_2020.parquet | 178,100 | permno, date, ret, prc, shrout | date 2020-01-02 to 2020-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2020.parquet | 172,850 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2020-01-02 to 2020-12-31 |
| data/raw/crsp_dsf_2021.parquet | 174,500 | permno, date, ret, prc, shrout | date 2021-01-04 to 2021-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2021.parquet | 170,749 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2021-01-04 to 2021-12-31 |
| data/raw/crsp_dsf_2022.parquet | 170,710 | permno, date, ret, prc, shrout | date 2022-01-03 to 2022-12-30 |
| data/raw/crsp_dsf_2023.parquet | 168,098 | permno, date, ret, prc, shrout | date 2023-01-03 to 2023-12-29 |
| data/raw/crsp_dsf_2024.parquet | 168,949 | permno, date, ret, prc, shrout | date 2024-01-02 to 2024-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2024.parquet | 167,016 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2024-01-02 to 2024-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2025.parquet | 163,590 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2025-01-02 to 2025-12-31 |
| data/team_pit/sp500_pit/crsp_dsf_v2_2026.parquet | 78,938 | permno, dlycaldt, dlyret, dlycap, dlyprc, shrout, dlydelflg, dlyretmissflg, permco, ticker, cusip | dlycaldt 2026-01-02 to 2026-06-30 |
