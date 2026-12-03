# Part A - Hypothesis Testing

## Significance Level

Alpha = 0.05

## 1. Shapiro-Wilk Normality Test

| Group | Statistic | P-value | Decision |
|---|---:|---:|---|

| Clear weather | 0.961879 | 0.000000 | Evidence against normality |

| Rain | 0.976336 | 0.000000 | Evidence against normality |


H0: The sampled delivery times follow a normal distribution.
H1: The sampled delivery times do not follow a normal distribution.

## 2. Clear Weather vs Rain

- H0: Delivery times have the same distribution/mean in both groups.
- H1: Delivery times differ between the two groups.
- Test used: Mann-Whitney U test
- Statistic: 5216525.000000
- P-value: 0.000000
- Decision: Reject H0
- Business interpretation: There is a statistically significant difference between clear-weather and rain delivery times.

## 3. Delivery Times Across Cities

- H0: Delivery times are the same across all five cities.
- H1: At least one city differs.
- Test used: Kruskal-Wallis test
- Statistic: 2.993592
- P-value: 0.558898
- Decision: Fail to reject H0
- Business interpretation: There is not enough statistical evidence of a difference in delivery times across the cities.

## 4. Chi-Square Test: Payment Mode vs Cancellation

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.
- Chi-square statistic: 182.224912
- Degrees of freedom: 3
- P-value: 0.000000
- Decision: Reject H0
- Business interpretation: Payment mode and cancellation are statistically associated. This does not prove that payment mode causes cancellation.

### Observed Frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected Frequencies

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

## 5. 95% Confidence Interval

- Sample size: 9568
- Sample mean: 53.916607
- Lower limit: 53.624911
- Upper limit: 54.208304

Interpretation: Using this approximate confidence-interval method, we are 95% confident that the population mean delivery time lies within the calculated interval.

## 6. Type I and Type II Errors

- Type I error: Rejecting a true null hypothesis. For the weather comparison, this means concluding that clear and rainy weather delivery times differ when they actually do not.

- Type II error: Failing to reject a false null hypothesis. For the weather comparison, this means missing a real difference between clear and rainy weather delivery times.


## 7. Important Note

A statistically significant association does not establish causation. Results describe the training dataset and do not automatically prove the same pattern in every future order.
