# Joint shortlist and audit design

Run from this directory (Python 3.12, NumPy, SciPy, pandas, matplotlib).
Use the versions in versions.txt. No raw records or voter identifiers are distributed.

    git clone --filter=blob:none --no-checkout https://github.com/COMSOC-Community/pabutools.git ../pabutools
    git -C ../pabutools -c core.autocrlf=false checkout 654111ee2adc370573edb772f718e1c5ac87cfe1 -- tests/pabulib/All
    OPENBLAS_NUM_THREADS=1 python run.py ../pabutools/tests/pabulib/All
    python verify.py
    python summary.py
    python guard.py
    python plots.py

The combined SHA-256 in run.py checks all 180 named Pabulib inputs. Original terms apply. The optional second path holds Lodz and Zabrze if files are split. Output results.csv: one record per policy and design. Join by city, year and draw holding tol, cap, price, ratio and reserve fixed. The pilot order seed reuses the year and draw across cities; comparisons are descriptive. total includes the pilot; left excludes both pilot batches. t = transfers, s = additional within-district replacements. sample is the attempted audit, not total paid. Blank forecast means direct completion; passflag denotes acceptance before fallback, including identity. full_t = -1 means no eligible passing menu entry after completion. valid and projected are auxiliary unrestricted counts (projected set to zero on direct completion); do not interpret these as cap-specific feasibility. No real fees, implementation or prospective trial. CSV summaries round to four decimals. See manuscript for equations and limitations.
