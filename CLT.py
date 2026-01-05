import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt
from typing import Tuple, Dict

# CONFIGURATION =================================================================================
"Feel free to change values to experiment"

# Sample sizes to test (small to large samples)
SAMPLE_SIZES = [5, 10, 30, 100, 500]

# Number of times we'll draw samples of each size
NUM_REPLICATES = 5000

# Random seed for reproducibility, you can change 42 but why?
RANDOM_SEED = 42


# DISTRIBUTIONS ================================================================================

class DistributionSampler:
    """
    Class for different probability distributions.
    """
    
    def __init__(self, name: str, mean: float, variance: float):
        self.name = name
        self.mean = mean
        self.variance = variance
        self.std = np.sqrt(variance) if np.isfinite(variance) else np.inf
    
    def has_finite_variance(self) -> bool:
        """Check if this distribution has finite variance."""
        return np.isfinite(self.variance)


class NormalSampler(DistributionSampler):
    """
    Standard Normal distribution
    
    Basically our control, it's already normal, so CLT should
    work immediately even for small sample sizes.
    """
    
    def __init__(self, mu: float = 0.0, sigma: float = 1.0):
        self.mu = mu
        self.sigma = sigma
        super().__init__(f"Normal(mu={mu},sigma^2={sigma**2})", mu, sigma**2)
    
    def sample(self, size: int, rng: np.random.RandomState) -> np.ndarray:
        return rng.normal(self.mu, self.sigma, size)


class UniformSampler(DistributionSampler):
    """
    Uniform distribution.
    
    Nice symmetric distribution that's definitely not normal.
    Mean = 0.5, Variance = 1/12
    """
    
    def __init__(self):
        mean = 0.5
        variance = 1/12
        super().__init__("Uniform(0,1)", mean, variance)
    
    def sample(self, size: int, rng: np.random.RandomState) -> np.ndarray:
        return rng.uniform(0, 1, size)


class ExponentialSampler(DistributionSampler):
    """
    Exponential distribution.
    
    This has a long tail, so it's a good test
    of whether CLT can handle asymmetric distributions.
    """
    
    def __init__(self, lam: float = 1.0):
        self.lam = lam
        mean = 1 / lam
        variance = 1 / (lam ** 2)
        super().__init__(f"Exponential(lambda={lam})", mean, variance)
    
    def sample(self, size: int, rng: np.random.RandomState) -> np.ndarray:
        return rng.exponential(1/self.lam, size)


class BinomialSampler(DistributionSampler):
    """
    Binomial distribution
    The standard discrete distribution, becomes more bell-shaped as n increases.
    """
    
    def __init__(self, n: int = 20, p: float = 0.5):
        self.n = n
        self.p = p
        mean = n * p
        variance = n * p * (1 - p)
        super().__init__(f"Binomial(n={n},p={p})", mean, variance)
    
    def sample(self, size: int, rng: np.random.RandomState) -> np.ndarray:
        return rng.binomial(self.n, self.p, size)


class PoissonSampler(DistributionSampler):
    """
    Poisson distribution
    
    Interesting because mean equals variance!
    """
    
    def __init__(self, lam: float = 5.0):
        self.lam = lam
        super().__init__(f"Poisson(lambda={lam})", lam, lam)
    
    def sample(self, size: int, rng: np.random.RandomState) -> np.ndarray:
        return rng.poisson(self.lam, size)


class ParetoSampler(DistributionSampler):
    """
    Pareto distribution.
    Heavy-tailed distribution.
    
    When alpha <= 2, this has infinite variance, which makes CLT converge
    much more slowly. Great test case!
    """
    
    def __init__(self, alpha: float = 1.5, x_m: float = 1.0):
        self.alpha = alpha
        self.x_m = x_m
        
        # Calculate moments - some may be infinite!
        if alpha > 1:
            mean = (alpha * x_m) / (alpha - 1)
        else:
            mean = np.inf
        
        if alpha > 2:
            variance = (x_m ** 2 * alpha) / ((alpha - 1) ** 2 * (alpha - 2))
        else:
            variance = np.inf
        
        super().__init__(f"Pareto(alpha={alpha})", mean, variance)
    
    def sample(self, size: int, rng: np.random.RandomState) -> np.ndarray:
        # Using X = x_m * U^(-1/alpha)
        u = rng.uniform(0, 1, size)
        return self.x_m * (u ** (-1 / self.alpha))


# sIMULATION ==============================================================================

def simulate_clt(sampler: DistributionSampler, 
                 sample_sizes: list, 
                 num_replicates: int,
                 random_seed: int) -> Dict:
    """
    Run the CLT simulation for one distribution.

    Returns a dictionary with sample means for each sample size.
    """
    rng = np.random.RandomState(random_seed)
    
    sample_means = {}
    for n in sample_sizes:
        # Generate all samples at once for efficiency
        all_samples = np.array([sampler.sample(n, rng) for _ in range(num_replicates)])
        sample_means[n] = np.mean(all_samples, axis=1)
    
    return {
        'sample_sizes': sample_sizes,
        'sample_means': sample_means,
        'mean': sampler.mean,
        'variance': sampler.variance,
        'std': sampler.std,
    }


# STATS ANALYSIS=======================================================================

def compute_ks_distance(sample_means: np.ndarray, 
                       theoretical_mean: float, 
                       theoretical_se: float) -> float:
    """
    Kolmogorov-Smirnov test.
    
    Basically smaller = closer to normal
    """
    # Handle edge cases where we can't normalize
    if not np.isfinite(theoretical_se) or theoretical_se == 0:
        return np.nan
    
    normalized = (sample_means - theoretical_mean) / theoretical_se
    ks_stat, _ = stats.kstest(normalized, 'norm')
    return ks_stat


def compute_anderson_darling(sample_means: np.ndarray,
                             theoretical_mean: float,
                             theoretical_se: float) -> float:
    """
    Anderson-Darling test
    
    It is more sensitive to deviations in the tails than KS,
    which is pretty useful mainly for financial applications where
    the tail behavior matters a lot, thats what I read up.
    """
    if not np.isfinite(theoretical_se) or theoretical_se == 0:
        return np.nan
    
    normalized = (sample_means - theoretical_mean) / theoretical_se
    result = stats.anderson(normalized, dist='norm')
    return result.statistic


def calc_convergence_metrics(results: Dict, sampler: DistributionSampler) -> pd.DataFrame:
    """
    Calculate how well the sampling distribution matches normality.
    """
    metrics = []
    
    for n in results['sample_sizes']:
        sample_means = results['sample_means'][n]
        theoretical_se = sampler.std / np.sqrt(n)
        
        metrics.append({
            'n': n,
            'KS_Distance': compute_ks_distance(sample_means, sampler.mean, theoretical_se),
            'AD_Statistic': compute_anderson_darling(sample_means, sampler.mean, theoretical_se),
            'Skewness': skew(sample_means),
            'Kurtosis': kurtosis(sample_means),
        })
    
    return pd.DataFrame(metrics)


# PLOTS ============================================================================

def metrics_plot(metrics_dict: Dict[str, pd.DataFrame],
                           figsize: Tuple[int, int] = (16, 5)):
    """
    Compare convergence across all distributions.
    
    Shows KS distance, skewness, kurtosis, and convergence rate.
    The convergence rate plot shows that distance decreases as O(1/√n).
    """
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    
    fig.suptitle('Convergence Comparison Across Distributions', 
                 fontsize=16, fontweight='bold')
    
    # Just being consistant with colors
    colors = plt.cm.tab10(np.linspace(0, 1, len(metrics_dict)))
    
    for idx, (name, df) in enumerate(metrics_dict.items()):
        color = colors[idx]
        
        # Panel 1: KS Distance 
        axes[0].loglog(df['n'], df['KS_Distance'], 
                      marker='o', label=name, linewidth=2, 
                      markersize=6, color=color)
        
        # Panel 2: Skewness 
        axes[1].semilogx(df['n'], df['Skewness'], 
                        marker='o', label=name, linewidth=2,
                        markersize=6, color=color)
        
        # Panel 3: Kurtosis 
        axes[2].semilogx(df['n'], df['Kurtosis'], 
                        marker='o', label=name, linewidth=2,
                        markersize=6, color=color)
        
        # Panel 4: Convergence rate analysis 
        axes[3].loglog(df['n'], df['KS_Distance'],
                      marker='o', label=name, linewidth=2,
                      markersize=6, color=color)
    
    # Add theoretical 1/√n reference line to convergence rate plot
    n_ref = np.array([5, 500])
    reference = 0.3 / np.sqrt(n_ref)
    axes[3].loglog(n_ref, reference, 'k--', linewidth=2, 
                  alpha=0.6, label='O(1/√n) reference')
    
    # Setup each subplot
    axes[0].set_xlabel('Sample Size (n)', fontsize=11)
    axes[0].set_ylabel('KS Distance', fontsize=11)
    axes[0].set_title('Normality Test', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=8, loc='best')
    axes[0].grid(True, alpha=0.3, which='both', linestyle='--')
    
    axes[1].set_xlabel('Sample Size (n)', fontsize=11)
    axes[1].set_ylabel('Skewness', fontsize=11)
    axes[1].set_title('Asymmetry Decay', fontsize=12, fontweight='bold')
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1].legend(fontsize=8, loc='best')
    axes[1].grid(True, alpha=0.3, linestyle='--')
    
    axes[2].set_xlabel('Sample Size (n)', fontsize=11)
    axes[2].set_ylabel('Excess Kurtosis', fontsize=11)
    axes[2].set_title('Tail Behavior', fontsize=12, fontweight='bold')
    axes[2].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[2].legend(fontsize=8, loc='best')
    axes[2].grid(True, alpha=0.3, linestyle='--')
    
    axes[3].set_xlabel('Sample Size (n)', fontsize=11)
    axes[3].set_ylabel('KS Distance', fontsize=11)
    axes[3].set_title('Convergence Rate', fontsize=12, fontweight='bold')
    axes[3].legend(fontsize=8, loc='best')
    axes[3].grid(True, alpha=0.3, which='both', linestyle='--')
    
    plt.tight_layout()
    return fig


# MAIN ===========================================================================

def main():
    """Run the full CLT demonstration."""
    
    print("--- Central Limit Theorem Demonstration ---")
    print(f"\nSimulating with {NUM_REPLICATES} replicates per sample size...")
    print(f"Sample sizes: {SAMPLE_SIZES}\n")                                        # Usefull because you can check back in the terminal what sizes / replicates were used, just a safety thing for me.
    
    # Sets up all distributions
    samplers = [
        NormalSampler(mu=0, sigma=1),
        UniformSampler(),
        ExponentialSampler(lam=1.0),
        BinomialSampler(n=20, p=0.5),
        PoissonSampler(lam=5.0),
        ParetoSampler(alpha=1.5, x_m=1.0),
    ]
    
    # Warn about distributions with infinite variance, just for clarity
    for sampler in samplers:
        if not sampler.has_finite_variance():
            print(f"Note: {sampler.name} has infinite variance - "
                  f"expect slower convergence to normality.")
    
    if any(not s.has_finite_variance() for s in samplers):
        print()
    
    # Run simulations
    all_metrics = {}
    for sampler in samplers:
        print(f"Processing {sampler.name}...")
        results = simulate_clt(sampler, SAMPLE_SIZES, NUM_REPLICATES, RANDOM_SEED)
        all_metrics[sampler.name] = calc_convergence_metrics(results, sampler)
    
    print("\n" + "=" * 65)
    
    # Shows final convergence metrics
    print(f"\nConvergence Metrics (n={SAMPLE_SIZES[-1]}):")
    print("-" * 65)
    
    summary_data = []
    for name, metrics_df in all_metrics.items():
        final = metrics_df[metrics_df['n'] == SAMPLE_SIZES[-1]].iloc[0]
        summary_data.append({
            'Distribution': name,
            'KS_Distance': f"{final['KS_Distance']:.4f}",
            'AD_Statistic': f"{final['AD_Statistic']:.4f}",
            'Skewness': f"{final['Skewness']:.4f}",
            'Kurtosis': f"{final['Kurtosis']:.4f}",
        })
    
    print(pd.DataFrame(summary_data).to_string(index=False))
    print()
    
    # Sets up graphs
    metrics_plot(all_metrics)
    
    print("\nGraphs displayed, close to exit")
    plt.show()


if __name__ == "__main__":
    main()