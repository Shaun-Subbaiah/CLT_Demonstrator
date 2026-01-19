# Central Limit Theorem Demonstrator

## Introduction

The Central Limit Theorem (CLT) is a pretty neat part of probability theory, it tells us that when you average a bunch of random samples, the distribution of those averages goes toward a normal distribution, regardless of what the original distribution looked like. It's why the normal distribution pops up everywhere in statistics and why we can use techniques like confidence intervals and hypothesis tests even when our data isn't perfectly normal.

This project is a visual demonstration of the CLT in action. I built it mainly to strengthen my skills with mathematical modeling in R and Python but also to see how different distributions converge to normality as sample size increases, and also to explore some of the edge cases where convergence is slower (like heavy-tailed distributions).

**Available in both Python and R!** - They both are prettymuch the same so use whichever you feel is best

## How to Use

### Python Version

#### Requirements
- Any newer version likely python 3.x and up should work
- numpy
- pandas
- scipy
- matplotlib

#### Running the Program
Just run the script:
```
python CLT.py
```
Feel free to make changes to the configuration section in the code to modify the tests.
That's it! The program will automatically simulate, analyze, and display results.


### R Version

#### Requirements
- Any version of R
- dplyr
- ggplot2
- grid (comes with base R)


#### Running the Program
Run the script in RStudio:
```
rscript CLT.R
```
Again, feel free to change up the configuration settings in the code to modify the outcomes. Graphs and information will be displayed accordingly.

**Important note:** When I tested this, the R version didn't display the graphs properly when I ran it in VS Code, but it worked perfectly in RStudio. If you have similar problems, try using RStudio.


### Customizing Parameters

Both versions have identical configuration sections at the top of the file. You can modify:
- `SAMPLE_SIZES`: Which sample sizes to test (default: [5, 10, 30, 100, 500])
- `NUM_REPLICATES`: How many times to draw samples (default: 5000)
- `RANDOM_SEED`: For reproducibility (default: 42)

Just edit these values and re-run the script!

## What It Does

The program demonstrates CLT convergence across six distributions:

1. **Normal(μ=0, σ²=1)** - Our control group. Already normal, so should converge immediately.
2. **Uniform(0,1)** - Symmetric but definitely not normal. Bounded on both sides.
3. **Exponential(λ=1)** - Right-skewed with a long tail. Tests asymmetric convergence.
4. **Binomial(n=20, p=0.5)** - Discrete distribution, like bell-shaped already.
5. **Poisson(λ=5)** - Another discrete distribution where mean equals variance.
6. **Pareto(α=1.5)** - Has infinite variance, so CLT convergence is much slower.

For each distribution and sample size, the program:
- Draws 5000 samples of that size
- Calculates the mean of each sample
- Analyzes how "normal" these sample means look using statistical tests

The output includes:
- A terminal summary table showing final convergence metrics at n=500
- A 4 panel comparison graph set showing:
  - Kolmogorov-Smirnov distance (overall normality test)
  - Skewness decay (measures asymmetry)
  - Kurtosis decay (measures tail behavior)
  - Convergence rate analysis with O(1/√n) reference line

## How It Works

### The Core Idea
The CLT says that if you have n independent samples from any distribution with mean μ and variance σ², then the sample mean follows approximately:

**X̄ ~ N(μ, σ²/n)**

As n gets larger, this approximation gets better. The key point is that the variance of the sample mean decreases as 1/n, while the distribution shape converges to normal.

### Implementation Details

Both versions follow the same structure, each distribution stores its theoretical mean and variance, along with a method to generate samples.

Both programs use vectorized operations to generate all samples at once, which is way faster than looping. 

### Statistical Tests

Both versions have:
- **Kolmogorov-Smirnov test**: Measures the maximum distance between the measured CDF and theoretical normal CDF
- **Anderson-Darling test**: Similar to KS but gives more weight to tail deviations

## Limitations and Improvements

### Current Limitations

1. **Infinite Variance Handling**: The Pareto distribution with α=1.5 has infinite variance, so the theoretical standard error is infinite. The code handles this pretty well and returns NaN for the statistical tests, but it means those metrics aren't as useful for comparing convergence rates. Since a few very large values can overwhelm the results, it makes more sense to compare convergence using statistics that ignore or maybe reduce the weight of extremes, like trimmed averages or medians.

3. **Single Plot View**: The program only shows the comparison plot across all distributions. Individual distribution convergence plots with histograms and QQ-plots would be useful for understanding what's happening at each sample size, but I didnt include them because it looked chaotic with so many graph windows on python and for R, I dont even know.

4. **R Plotting Environment**: The R version's grid-based plotting works best in RStudio. Other R environments (like VS Code's R extension) may not display the plots correctly due to viewport handling differences.

### Potential Improvements

- **Interactive visualization**: Using Plotly (Python) or plotly (R) instead of static plots would allow zooming and hovering to see exact values
- **Confidence bands**: Add confidence intervals around the convergence metrics to show sampling uncertainty
- **Berry-Esseen bounds**: Calculate and overlay the theoretical convergence bounds
- **Save functionality**: Option to export plots and metrics to files for presentations


