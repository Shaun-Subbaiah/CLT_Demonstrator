library(dplyr)
library(ggplot2)
library(grid)

# CONFIGURATION ====================================================
"Feel free to change values to experiment"

# Sample sizes to test (small to large samples)
SAMPLE_SIZES <- c(5, 10, 30, 100, 500)

# Number of times we'll draw samples of each size
NUM_REPLICATES <- 5000

# Random seed for reproducibility, 42 because why not
RANDOM_SEED <- 42


# DISTRIBUTIONS ============================================================

create_distribution <- function(name, mean, variance, sample_fn) {
  structure(
    list(
      name = name,
      mean = mean,
      variance = variance,
      std = ifelse(is.finite(variance), sqrt(variance), Inf),
      sample_fn = sample_fn
    ),
    class = "distribution"
  )
}

# Generic sampling function
sample_distribution <- function(dist, n) {
  dist$sample_fn(n)
}

# Check if distribution has finite variance
has_finite_variance <- function(dist) {
  is.finite(dist$variance)
}

# Standard Normal distribution
create_normal <- function(mu = 0, sigma = 1) {
  sample_fn <- function(n) {
    rnorm(n, mean = mu, sd = sigma)
  }
  
  create_distribution(
    name = sprintf("Normal(mu=%g,sigma^2=%g)", mu, sigma^2),
    mean = mu,
    variance = sigma^2,
    sample_fn = sample_fn
  )
}

# Uniform distribution.
# Mean = 0.5, Variance = 1/12
create_uniform <- function() {
  sample_fn <- function(n) {
    runif(n, min = 0, max = 1)
  }
  
  create_distribution(
    name = "Uniform(0,1)",
    mean = 0.5,
    variance = 1/12,
    sample_fn = sample_fn
  )
}

# Exponential distribution.
# Mean = 1/lambda, Variance = 1/lambda^2
create_exponential <- function(lambda = 1.0) {
  sample_fn <- function(n) {
    rexp(n, rate = lambda)
  }
  
  mean <- 1 / lambda
  variance <- 1 / (lambda^2)
  
  create_distribution(
    name = sprintf("Exponential(lambda=%g)", lambda),
    mean = mean,
    variance = variance,
    sample_fn = sample_fn
  )
}

# Binomial distribution
create_binomial <- function(n_trials = 20, p = 0.5) {
  sample_fn <- function(n) {
    rbinom(n, size = n_trials, prob = p)
  }
  
  mean <- n_trials * p
  variance <- n_trials * p * (1 - p)
  
  create_distribution(
    name = sprintf("Binomial(n=%d,p=%g)", n_trials, p),
    mean = mean,
    variance = variance,
    sample_fn = sample_fn
  )
}

# Poisson distribution
# Mean = Variance
create_poisson <- function(lambda = 5.0) {
  sample_fn <- function(n) {
    rpois(n, lambda = lambda)
  }
  
  create_distribution(
    name = sprintf("Poisson(lambda=%g)", lambda),
    mean = lambda,
    variance = lambda,
    sample_fn = sample_fn
  )
}

# Pareto distribution.
# Mean exists if alpha > 1, Variance exists if alpha > 2
create_pareto <- function(alpha = 1.5, x_m = 1.0) {
  sample_fn <- function(n) {
    # Using X = x_m * U^(-1/alpha)
    u <- runif(n)
    x_m * (u^(-1/alpha))
  }
  
  # Calculate mean and variance
  mean <- if (alpha > 1) {
    (alpha * x_m) / (alpha - 1)
  } else {
    Inf
  }
  
  variance <- if (alpha > 2) {
    (x_m^2 * alpha) / ((alpha - 1)^2 * (alpha - 2))
  } else {
    Inf
  }
  
  create_distribution(
    name = sprintf("Pareto(alpha=%g)", alpha),
    mean = mean,
    variance = variance,
    sample_fn = sample_fn
  )
}


# SIMULATION ===========================================================

# Run the CLT simulation for one distribution.
#
# Returns a list with sample means for each sample size.
simulate_clt <- function(dist, sample_sizes, num_replicates) {
  sample_means <- list()
  
  for (n in sample_sizes) {
    # Generate all samples at once for efficiency
    all_samples <- replicate(num_replicates, sample_distribution(dist, n))
    sample_means[[as.character(n)]] <- colMeans(all_samples)
  }
  
  list(
    sample_sizes = sample_sizes,
    sample_means = sample_means,
    mean = dist$mean,
    variance = dist$variance,
    std = dist$std
  )
}


# STATS ANALYSIS=======================================================================

# Kolmogorov-Smirnov test.
# 
# Basically smaller = closer to normal
compute_ks_distance <- function(sample_means, theoretical_mean, theoretical_se) {
  # Handle edge cases where we can't normalize
  if (!is.finite(theoretical_se) || theoretical_se == 0) {
    return(NA)
  }
  
  normalized <- (sample_means - theoretical_mean) / theoretical_se
  ks_result <- ks.test(normalized, "pnorm")
  ks_result$statistic
}

# Anderson-Darling (AD) test
# 
# It weighs the tail heavier than KS,
# which is pretty useful mainly for financial applications where
# the tail behavior matters a lot, thats what I read up.
compute_anderson_darling <- function(sample_means, theoretical_mean, theoretical_se) {
  if (!is.finite(theoretical_se) || theoretical_se == 0) {
    return(NA)
  }
  
  normalized <- (sample_means - theoretical_mean) / theoretical_se
  # Manually making the AD test because R doesnt have it by default
  n <- length(normalized)
  sorted <- sort(normalized)
  i <- 1:n
  
  # AD statistic formula
  ad_stat <- -n - sum((2*i - 1) * (log(pnorm(sorted)) + log(1 - pnorm(sorted[n + 1 - i])))) / n
  ad_stat
}

# Calculate how well the sampling distribution matches normality.
calc_convergence_metrics <- function(results, dist) {
  metrics <- data.frame()
  
  for (n in results$sample_sizes) {
    sample_means <- results$sample_means[[as.character(n)]]
    theoretical_se <- dist$std / sqrt(n)
    
    # Compute skewness manually
    m3 <- mean((sample_means - mean(sample_means))^3)
    s3 <- sd(sample_means)^3
    skewness <- m3 / s3
    
    # Compute excess kurtosis manually (normal = 0)
    m4 <- mean((sample_means - mean(sample_means))^4)
    s4 <- sd(sample_means)^4
    kurtosis <- m4 / s4 - 3
    
    metrics <- rbind(metrics, data.frame(
      n = n,
      KS_Distance = compute_ks_distance(sample_means, dist$mean, theoretical_se),
      AD_Statistic = compute_anderson_darling(sample_means, dist$mean, theoretical_se),
      Skewness = skewness,
      Kurtosis = kurtosis
    ))
  }
  
  metrics
}


# PLOTS ============================================================================

# Compare convergence across all distributions.
# 
# Shows KS distance, skewness, kurtosis, and convergence rate.
# The convergence rate plot shows that distance decreases as O(1/√n).
metrics_plot <- function(metrics_list) {
  # Combine all metrics into one dataframe
  all_metrics <- bind_rows(lapply(names(metrics_list), function(name) {
    metrics_list[[name]] %>% mutate(Distribution = name)
  }))
  
  # Panel 1: KS Distance 
  p1 <- ggplot(all_metrics, aes(x = n, y = KS_Distance, color = Distribution, group = Distribution)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2.5) +
    scale_x_log10() +
    scale_y_log10() +
    labs(x = "Sample Size (n)", y = "KS Distance", title = "Normality Test") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 10),
      legend.position = "none",
      panel.grid.minor = element_line(linetype = "dashed", alpha = 0.3)
    )
  
  # Panel 2: Skewness 
  p2 <- ggplot(all_metrics, aes(x = n, y = Skewness, color = Distribution, group = Distribution)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2.5) +
    geom_hline(yintercept = 0, linetype = "dashed", alpha = 0.5) +
    scale_x_log10() +
    labs(x = "Sample Size (n)", y = "Skewness", title = "Asymmetry Decay") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 10),
      legend.position = "none",
      panel.grid.minor = element_line(linetype = "dashed", alpha = 0.3)
    )
  
  # Panel 3: Kurtosis 
  p3 <- ggplot(all_metrics, aes(x = n, y = Kurtosis, color = Distribution, group = Distribution)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2.5) +
    geom_hline(yintercept = 0, linetype = "dashed", alpha = 0.5) +
    scale_x_log10() +
    labs(x = "Sample Size (n)", y = "Excess Kurtosis", title = "Tail Behavior") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 10),
      legend.position = "none",
      panel.grid.minor = element_line(linetype = "dashed", alpha = 0.3)
    )
  
  # Panel 4: Convergence rate analysis 
  # Add theoretical 1/√n reference line
  n_ref <- c(5, 500)
  reference <- 0.3 / sqrt(n_ref)
  ref_df <- data.frame(n = n_ref, y = reference)
  
  p4 <- ggplot(all_metrics, aes(x = n, y = KS_Distance, color = Distribution, group = Distribution)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2.5) +
    geom_line(data = ref_df, aes(x = n, y = y), 
              color = "black", linetype = "dashed", linewidth = 1, 
              alpha = 0.6, inherit.aes = FALSE) +
    annotate("text", x = 100, y = 0.05, label = "O(1/√n) reference", 
             size = 3, hjust = 0.5) +
    scale_x_log10() +
    scale_y_log10() +
    labs(x = "Sample Size (n)", y = "KS Distance", title = "Convergence Rate") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 10),
      legend.position = "none",
      panel.grid.minor = element_line(linetype = "dashed", alpha = 0.3)
    )
  
  # Create a dummy plot just for the legend
  p_legend <- ggplot(all_metrics, aes(x = n, y = KS_Distance, color = Distribution, group = Distribution)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2.5) +
    theme_minimal() +
    theme(
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.text = element_text(size = 8)
    )
  
  # Extract the legend using ggplotGrob
  g_legend <- ggplotGrob(p_legend)
  legend_index <- which(sapply(g_legend$grobs, function(x) x$name) == "guide-box")
  legend <- g_legend$grobs[[legend_index]]
  
  # Use grid to arrange plots
  grid.newpage()
  
  # Define layout grid: row 1 for title, row 2 for plots, row 3 for legend
  pushViewport(viewport(layout = grid.layout(nrow = 3, ncol = 4,
                                             heights = unit(c(1, 10, 1.5), c("lines", "null", "lines")))))
  
  # Add main title
  pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 1:4))
  grid.text("Convergence Comparison Across Distributions",
            gp = gpar(fontsize = 14, fontface = "bold"))
  popViewport()
  
  # Plot each panel
  pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 1))
  print(p1, newpage = FALSE)
  popViewport()
  
  pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 2))
  print(p2, newpage = FALSE)
  popViewport()
  
  pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 3))
  print(p3, newpage = FALSE)
  popViewport()
  
  pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 4))
  print(p4, newpage = FALSE)
  popViewport()
  
  # Add shared legend at bottom
  pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 1:4))
  grid.draw(legend)
  popViewport()
}


# MAIN ===========================================================================

main <- function() {
  cat("--- Central Limit Theorem Demonstration ---\n")
  cat(sprintf("\nSimulating with %d replicates per sample size...\n", NUM_REPLICATES))
  cat(sprintf("Sample sizes: %s\n\n", paste(SAMPLE_SIZES, collapse = ", ")))
  
  # Set random seed for reproducibility
  set.seed(RANDOM_SEED)
  
  # Sets up all distributions
  distributions <- list(
    create_normal(mu = 0, sigma = 1),
    create_uniform(),
    create_exponential(lambda = 1.0),
    create_binomial(n_trials = 20, p = 0.5),
    create_poisson(lambda = 5.0),
    create_pareto(alpha = 1.5, x_m = 1.0)
  )
  
  # Warn about distributions with infinite variance, just for clarity
  infinite_var_found <- FALSE
  for (dist in distributions) {
    if (!has_finite_variance(dist)) {
      cat(sprintf("Note: %s has infinite variance - will likely have slower convergence to normality\n", 
                  dist$name))
      infinite_var_found <- TRUE
    }
  }
  
  if (infinite_var_found) {
    cat("\n")
  }
  
  # Run simulations
  all_metrics <- list()
  
  for (dist in distributions) {
    cat(sprintf("Processing %s...\n", dist$name))
    results <- simulate_clt(dist, SAMPLE_SIZES, NUM_REPLICATES)
    all_metrics[[dist$name]] <- calc_convergence_metrics(results, dist)
  }
  
  cat("\n", strrep("=", 65), "\n", sep = "")
  
  # Shows final convergence metrics
  cat(sprintf("\nConvergence Metrics (n=%d):\n", SAMPLE_SIZES[length(SAMPLE_SIZES)]))
  cat(strrep("-", 65), "\n", sep = "")
  
  summary_data <- data.frame()
  for (name in names(all_metrics)) {
    final_metrics <- all_metrics[[name]] %>% 
      filter(n == SAMPLE_SIZES[length(SAMPLE_SIZES)])
    
    summary_data <- rbind(summary_data, data.frame(
      Distribution = name,
      KS_Distance = sprintf("%.4f", final_metrics$KS_Distance),
      AD_Statistic = sprintf("%.4f", final_metrics$AD_Statistic),
      Skewness = sprintf("%.4f", final_metrics$Skewness),
      Kurtosis = sprintf("%.4f", final_metrics$Kurtosis)
    ))
  }
  
  # Print formatted table
  print(summary_data, row.names = FALSE)
  cat("\n")
  
  # Sets up graphs
  metrics_plot(all_metrics)
  
  cat("\nGraphs displayed, analysis complete!\n")
}

# Run the demonstration
main()