
import pandas as pd
import numpy as np

from scipy import stats


# =====================================================
# STEP 1: LOAD TRAINING DATA
# =====================================================

train = pd.read_csv("data/train_imputed.csv")

print("Training rows:", len(train))

results = []


# =====================================================
# STEP 2: SHAPIRO-WILK NORMALITY TEST
# Compare clear weather and rain
# =====================================================

rng = np.random.default_rng(42)

clear_data = train.loc[
    train["weather"] == "clear",
    "delivery_time_min"
].dropna()

rain_data = train.loc[
    train["weather"] == "rain",
    "delivery_time_min"
].dropna()

if len(clear_data) < 500 or len(rain_data) < 500:
    raise ValueError("Not enough observations for 500-row samples.")

clear_sample = rng.choice(clear_data.to_numpy(), size=500, replace=False)
rain_sample = rng.choice(rain_data.to_numpy(), size=500, replace=False)

clear_shapiro = stats.shapiro(clear_sample)
rain_shapiro = stats.shapiro(rain_sample)

print("\n1. SHAPIRO-WILK NORMALITY TEST")

print(
    f"Clear weather: statistic={clear_shapiro.statistic:.6f}, "
    f"p-value={clear_shapiro.pvalue:.6f}"
)

print(
    f"Rain weather: statistic={rain_shapiro.statistic:.6f}, "
    f"p-value={rain_shapiro.pvalue:.6f}"
)

alpha = 0.05

clear_normal = clear_shapiro.pvalue > alpha
rain_normal = rain_shapiro.pvalue > alpha

print("\nNormality interpretation:")

if clear_normal:
    print("Clear weather sample: No evidence against normality.")
else:
    print("Clear weather sample: Evidence against normality.")

if rain_normal:
    print("Rain sample: No evidence against normality.")
else:
    print("Rain sample: Evidence against normality.")


# =====================================================
# STEP 3: COMPARE CLEAR WEATHER AND RAIN
# T-test if both samples pass normality; otherwise MWU
# =====================================================

print("\n2. CLEAR WEATHER VS RAIN")

if clear_normal and rain_normal:

    comparison_test = stats.ttest_ind(
        clear_data,
        rain_data,
        equal_var=False
    )

    comparison_name = "Welch independent samples t-test"

else:

    comparison_test = stats.mannwhitneyu(
        clear_data,
        rain_data,
        alternative="two-sided"
    )

    comparison_name = "Mann-Whitney U test"


print("Test used:", comparison_name)
print(f"Statistic: {comparison_test.statistic:.6f}")
print(f"P-value: {comparison_test.pvalue:.6f}")

if comparison_test.pvalue < alpha:
    comparison_decision = "Reject H0"
    comparison_interpretation = (
        "There is a statistically significant difference "
        "between clear-weather and rain delivery times."
    )
else:
    comparison_decision = "Fail to reject H0"
    comparison_interpretation = (
        "There is not enough statistical evidence of a "
        "difference between clear-weather and rain delivery times."
    )

print("Decision:", comparison_decision)
print("Business interpretation:", comparison_interpretation)


# =====================================================
# STEP 4: COMPARE DELIVERY TIMES ACROSS FIVE CITIES
# =====================================================

print("\n3. DELIVERY TIME COMPARISON ACROSS CITIES")

city_names = sorted(train["city"].dropna().unique())

city_groups = [
    train.loc[
        train["city"] == city,
        "delivery_time_min"
    ].dropna().to_numpy()
    for city in city_names
]

# Use ANOVA if both weather samples passed normality.
# Otherwise use Kruskal-Wallis as specified in the project task.

if clear_normal and rain_normal:

    city_test = stats.f_oneway(*city_groups)
    city_test_name = "One-way ANOVA"

else:

    city_test = stats.kruskal(*city_groups)
    city_test_name = "Kruskal-Wallis test"


print("Test used:", city_test_name)
print(f"Statistic: {city_test.statistic:.6f}")
print(f"P-value: {city_test.pvalue:.6f}")

if city_test.pvalue < alpha:
    city_decision = "Reject H0"
    city_interpretation = (
        "At least one city has a statistically different "
        "delivery-time distribution or mean."
    )
else:
    city_decision = "Fail to reject H0"
    city_interpretation = (
        "There is not enough statistical evidence of a "
        "difference in delivery times across the cities."
    )

print("Decision:", city_decision)
print("Business interpretation:", city_interpretation)


# =====================================================
# STEP 5: CHI-SQUARE TEST
# Payment mode vs cancellation
# =====================================================

print("\n4. CHI-SQUARE TEST: PAYMENT MODE VS CANCELLATION")

observed = pd.crosstab(
    train["payment_mode"],
    train["cancelled"]
)

chi_stat, chi_pvalue, degrees_freedom, expected = (
    stats.chi2_contingency(observed)
)

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nObserved frequency table:")
print(observed)

print("\nExpected frequency table:")
print(expected_table.round(2))

print(f"\nChi-square statistic: {chi_stat:.6f}")
print(f"P-value: {chi_pvalue:.6f}")
print(f"Degrees of freedom: {degrees_freedom}")

if chi_pvalue < alpha:
    chi_decision = "Reject H0"
    chi_interpretation = (
        "Payment mode and cancellation are statistically associated. "
        "This does not prove that payment mode causes cancellation."
    )
else:
    chi_decision = "Fail to reject H0"
    chi_interpretation = (
        "There is not enough statistical evidence of an association "
        "between payment mode and cancellation."
    )

print("Decision:", chi_decision)
print("Business interpretation:", chi_interpretation)


# =====================================================
# STEP 6: 95% CONFIDENCE INTERVAL FOR MEAN DELIVERY TIME
# =====================================================

print("\n5. 95% CONFIDENCE INTERVAL")

delivery = train["delivery_time_min"].dropna()

sample_size = len(delivery)
sample_mean = delivery.mean()
sample_std = delivery.std(ddof=1)

margin_error = (
    1.96 * sample_std / np.sqrt(sample_size)
)

lower_limit = sample_mean - margin_error
upper_limit = sample_mean + margin_error

print(f"Sample size: {sample_size}")
print(f"Mean delivery time: {sample_mean:.6f}")
print(f"Sample standard deviation: {sample_std:.6f}")
print(f"Lower limit: {lower_limit:.6f}")
print(f"Upper limit: {upper_limit:.6f}")

print(
    f"95% Confidence Interval: "
    f"({lower_limit:.6f}, {upper_limit:.6f})"
)


# =====================================================
# STEP 7: SAVE RESULTS IN MARKDOWN REPORT
# =====================================================

report = []

report.append("# Part A - Hypothesis Testing\n")

report.append("## Significance Level\n")
report.append("Alpha = 0.05\n")

report.append("## 1. Shapiro-Wilk Normality Test\n")
report.append(
    "| Group | Statistic | P-value | Decision |\n"
    "|---|---:|---:|---|\n"
)

report.append(
    f"| Clear weather | {clear_shapiro.statistic:.6f} | "
    f"{clear_shapiro.pvalue:.6f} | "
    f"{'Pass normality check' if clear_normal else 'Evidence against normality'} |\n"
)

report.append(
    f"| Rain | {rain_shapiro.statistic:.6f} | "
    f"{rain_shapiro.pvalue:.6f} | "
    f"{'Pass normality check' if rain_normal else 'Evidence against normality'} |\n"
)

report.append(
    "\nH0: The sampled delivery times follow a normal distribution.\n"
    "H1: The sampled delivery times do not follow a normal distribution.\n"
)

report.append("## 2. Clear Weather vs Rain\n")
report.append(f"- H0: Delivery times have the same distribution/mean in both groups.")
report.append(f"- H1: Delivery times differ between the two groups.")
report.append(f"- Test used: {comparison_name}")
report.append(f"- Statistic: {comparison_test.statistic:.6f}")
report.append(f"- P-value: {comparison_test.pvalue:.6f}")
report.append(f"- Decision: {comparison_decision}")
report.append(f"- Business interpretation: {comparison_interpretation}\n")

report.append("## 3. Delivery Times Across Cities\n")
report.append("- H0: Delivery times are the same across all five cities.")
report.append("- H1: At least one city differs.")
report.append(f"- Test used: {city_test_name}")
report.append(f"- Statistic: {city_test.statistic:.6f}")
report.append(f"- P-value: {city_test.pvalue:.6f}")
report.append(f"- Decision: {city_decision}")
report.append(f"- Business interpretation: {city_interpretation}\n")

report.append("## 4. Chi-Square Test: Payment Mode vs Cancellation\n")
report.append("- H0: Payment mode and cancellation are independent.")
report.append("- H1: Payment mode and cancellation are associated.")
report.append(f"- Chi-square statistic: {chi_stat:.6f}")
report.append(f"- Degrees of freedom: {degrees_freedom}")
report.append(f"- P-value: {chi_pvalue:.6f}")
report.append(f"- Decision: {chi_decision}")
report.append(f"- Business interpretation: {chi_interpretation}\n")

report.append("### Observed Frequencies\n")
report.append(observed.to_markdown())

report.append("\n### Expected Frequencies\n")
report.append(expected_table.to_markdown(floatfmt=".2f"))

report.append("\n## 5. 95% Confidence Interval\n")
report.append(f"- Sample size: {sample_size}")
report.append(f"- Sample mean: {sample_mean:.6f}")
report.append(f"- Lower limit: {lower_limit:.6f}")
report.append(f"- Upper limit: {upper_limit:.6f}")
report.append(
    "\nInterpretation: Using this approximate confidence-interval "
    "method, we are 95% confident that the population mean delivery "
    "time lies within the calculated interval.\n"
)

report.append("## 6. Type I and Type II Errors\n")
report.append(
    "- Type I error: Rejecting a true null hypothesis. "
    "For the weather comparison, this means concluding that clear "
    "and rainy weather delivery times differ when they actually do not.\n"
)
report.append(
    "- Type II error: Failing to reject a false null hypothesis. "
    "For the weather comparison, this means missing a real difference "
    "between clear and rainy weather delivery times.\n"
)

report.append("\n## 7. Important Note\n")
report.append(
    "A statistically significant association does not establish "
    "causation. Results describe the training dataset and do not "
    "automatically prove the same pattern in every future order.\n"
)

with open(
    "reports/partA_hypothesis_tests.md",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(report))


print("\nReport saved: reports/partA_hypothesis_tests.md")
print("\nTask 8 completed successfully!")
