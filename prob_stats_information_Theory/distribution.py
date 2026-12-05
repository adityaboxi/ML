import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# ==========================================
# PART 1: Simulate Distributions (Real-World Data)
# ==========================================
print("--- PART 1: Simulating Real-World Data ---")

# 1. Bernoulli: Simulating 1,000 ad clicks (Click=1, No Click=0)
# Suppose the true click-through rate is 10%
true_click_rate = 0.10
clicks = np.random.binomial(n=1, p=true_click_rate, size=1000)
df_clicks = pd.DataFrame({"Clicked": clicks})
print(f"Simulated Ad Clicks: {df_clicks['Clicked'].sum()} clicks out of 1000")

# 2. Gaussian: Simulating 1,000 user ages (Mean=30, Std=5)
# Great for continuous data like age, height, or delivery times
true_mu, true_sigma = 30, 5
ages = np.random.normal(loc=true_mu, scale=true_sigma, size=1000)
df_ages = pd.DataFrame({"Age": ages})
print(f"Simulated Mean Age: {df_ages['Age'].mean():.2f} (True: {true_mu})")


# ==========================================
# PART 2: Estimate Parameters via MLE/MAP (From Scratch)
# ==========================================
print("\n--- PART 2: MLE vs MAP (Bernoulli Ad Clicks) ---")

n = len(clicks)
k = np.sum(clicks) # Number of successes

# 1. MLE (Maximum Likelihood Estimation)
# Formula: P = k / n
mle_theta = k / n

# 2. MAP (Maximum A Posteriori) with Beta Prior
# We use a Beta(alpha, beta) prior. 
# Let's say we strongly believe the true click rate is around 0.1, 
# so we set a prior with alpha=2, beta=18 (Mean = 2/(2+18) = 0.1)
alpha_prior, beta_prior = 2, 18
# Formula: (k + alpha - 1) / (n + alpha + beta - 2)
map_theta = (k + alpha_prior - 1) / (n + alpha_prior + beta_prior - 2)

print(f"MLE Estimate (trusts only data): {mle_theta:.4f}")
print(f"MAP Estimate (blends prior belief): {map_theta:.4f}")


# ==========================================
# PART 3: Compute KL Divergence (From Scratch)
# ==========================================
print("\n--- PART 3: KL Divergence ---")

def kl_divergence_bernoulli(p_true, q_model):
    """
    Computes KL Divergence for a Bernoulli distribution.
    Formula: P(x=1)*log(P/Q) + P(x=0)*log((1-P)/(1-Q))
    """
    # To avoid log(0) errors, we clip probabilities slightly
    eps = 1e-10
    p_true = np.clip(p_true, eps, 1-eps)
    q_model = np.clip(q_model, eps, 1-eps)
    
    kl = p_true * np.log(p_true / q_model) + \
         (1 - p_true) * np.log((1 - p_true) / (1 - q_model))
    return kl

# Let's compare our MLE and MAP models against the True Distribution (10%)
true_dist = true_click_rate
kl_mle = kl_divergence_bernoulli(true_dist, mle_theta)
kl_map = kl_divergence_bernoulli(true_dist, map_theta)

print(f"KL Divergence (True || MLE): {kl_mle:.6f}")
print(f"KL Divergence (True || MAP): {kl_map:.6f}")
print("Note: Lower KL means the model is closer to the true distribution.")


# ==========================================
# PART 4: Visualizations
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Gaussian Distribution (Ages)
axes[0].hist(df_ages['Age'], bins=30, density=True, alpha=0.6, color='skyblue', edgecolor='black')
axes[0].set_title('Simulated Real-World Data: User Ages')
axes[0].set_xlabel('Age')
axes[0].set_ylabel('Density')
axes[0].axvline(df_ages['Age'].mean(), color='red', linestyle='dashed', linewidth=2, label='Estimated Mean (MLE)')
axes[0].axvline(true_mu, color='green', linestyle='dotted', linewidth=2, label='True Mean')
axes[0].legend()

# Plot 2: MLE vs MAP Parameter Space (Bernoulli)
# We'll plot how MLE and MAP change as we get more data
n_samples = np.arange(1, 200)
mle_curve = []
map_curve = []

for i in n_samples:
    # Using the first 'i' samples
    ki = np.sum(clicks[:i])
    mle_i = ki / i
    map_i = (ki + alpha_prior - 1) / (i + alpha_prior + beta_prior - 2)
    mle_curve.append(mle_i)
    map_curve.append(map_i)

axes[1].plot(n_samples, mle_curve, label='MLE Estimate', color='red', alpha=0.7)
axes[1].plot(n_samples, map_curve, label='MAP Estimate (with Prior)', color='blue', alpha=0.7)
axes[1].axhline(true_click_rate, color='green', linestyle='dashed', label='True Rate (10%)')
axes[1].set_title('MLE vs MAP Learning Curves')
axes[1].set_xlabel('Number of Data Samples (n)')
axes[1].set_ylabel('Estimated Probability')
axes[1].set_ylim(0, 0.4)
axes[1].legend()

plt.tight_layout()
plt.show()