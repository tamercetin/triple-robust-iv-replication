Second referee assessment – reproducibility material

The exploratory checks use the mixed two-stratum design in Online Appendix S7.2.6. The true common effect is zero. The input is Triple_IV_JoE_Empirical_Replication.zip, included inside the author's Triple_IV_JoE_Replication_Companion.zip. Both programs require the numerical Python dependencies of the original alignment experiment.

Run the following commands with the path to the inner ZIP.
python check_penalty.py /path/to/Triple_IV_JoE_Empirical_Replication.zip output
python check_population.py /path/to/Triple_IV_JoE_Empirical_Replication.zip output

The first program checks the original 2,000 mixed-design method-by-draw rows at the original penalty of .02 and repeats the 1,000 paired replications with the common penalty set to .001. The gate formulas and variance construction are kept fixed. The penalty-dependent numerical tolerance changes from 1e-6 to 1e-8. sensitivity_summary.csv gives coverage counts and summaries across successful fits. sensitivity_paired.csv gives coverage differences on all 1,000 paired draws in probability units. sensitivity_draws.csv.gz contains the repeated fits at .001. replay.log records the original-scale replication check.

The second program evaluates exact population moments. population_roots.csv varies all common penalties using the original feature units. basis_scaling.csv holds the original .02 penalty and changes the units of only the shadow-interacted columns. These are distinct sensitivity analyses.

The smaller penalty and the feature rescalings were examined after the original results were known. These checks do not select a feasible penalty, estimate coverage under natural MNAR recording, or establish an advantage at equal coverage.
