import pandas as pd

# The CSV has no header row, so we supply column names ourselves.
# Each row is one student: (id, which activity they were assigned, their score).
data = pd.read_csv("learningOutcomes.csv", names=["id", "activity", "outcome"])

# ---------------------------------------------------------------
# Part (a): observed difference in sample means
# ---------------------------------------------------------------

# Boolean-mask filtering: (data['activity'] == 'activity1') builds a
# True/False Series, and indexing with it keeps only the matching rows.
activity1 = data[data['activity'] == 'activity1']
activity2 = data[data['activity'] == 'activity2']

# The real experiment's group sizes. We must keep these EXACT sizes when
# we build fake groups later: the null distribution should describe
# "random assignments of the same shape as the real one."
n1 = len(activity1)   # 542
n2 = len(activity2)   # 510

# d_obs is our test statistic: the difference of sample means that the
# real random assignment happened to produce. The whole question of
# part (b) is: how surprising is this number if the labels were meaningless?
mean1 = activity1["outcome"].mean()
mean2 = activity2["outcome"].mean()
d_obs = mean1 - mean2
print(f"mean1 = {mean1:.3f}, mean2 = {mean2:.3f}, observed diff = {d_obs:.3f}")

# ---------------------------------------------------------------
# Part (b): permutation test
# ---------------------------------------------------------------
# Null hypothesis H0: activity1 and activity2 outcomes are identically
# distributed — the activity a student got had NO effect on their score.
#
# Key consequence (exchangeability): if H0 is true, the labels are
# meaningless, so EVERY way of splitting the 1052 observed scores into
# groups of 542 and 510 was equally likely to be the split we observed.
# There are C(1052, 542) such splits — far too many to enumerate — so we
# SAMPLE random splits instead and let the Law of Large Numbers do the rest.
#
# p-value = P(|D| >= |d_obs| given H0)
#         = fraction of random relabelings whose difference of means is
#           at least as extreme as the one the real data produced.

N_TRIALS = 10000
outcomes = data["outcome"]   # the pooled scores; under H0 the labels don't matter

count_extreme = 0
for i in range(N_TRIALS):
    # sample(frac=1) draws 100% of the rows WITHOUT replacement, i.e. a
    # random shuffle. This is one uniform draw from all possible orderings,
    # which (after slicing below) is one uniform draw from all possible
    # splits — exactly the distribution H0 says our real split came from.
    #
    # reset_index(drop=True) matters: shuffled rows keep their old index
    # labels, and slicing below needs clean positions 0..1051.
    shuffled = outcomes.sample(frac=1).reset_index(drop=True)

    # Deal the shuffled pool into two DISJOINT groups of the original
    # sizes: every score used exactly once, just like a real assignment.
    # (Two independent .sample() calls would NOT work — the same student
    # could land in both groups, which is not a valid relabeling.)
    fake_group1 = shuffled[:n1]   # first 542 scores -> pretend "activity1"
    fake_group2 = shuffled[n1:]   # remaining 510   -> pretend "activity2"

    # The difference of means this fake assignment produces. Collecting
    # many of these builds the null distribution of D empirically —
    # no normal-curve assumption, no std formula needed.
    d_fake = fake_group1.mean() - fake_group2.mean()

    # Two-sided comparison: "as extreme or more extreme" means extreme in
    # EITHER direction, so we compare absolute values. This is the
    # Bernoulli indicator Z_i = 1{|D_i| >= |d_obs|}, whose success
    # probability is exactly the true p-value.
    if abs(d_fake) >= abs(d_obs):
        count_extreme += 1

# Monte Carlo estimate: p_hat = (1/N) * sum(Z_i) -> p as N grows.
# With N = 10000 the standard error sqrt(p(1-p)/N) is at most 0.005,
# so the estimate is plenty precise for a 0.05 significance decision.
p_value = count_extreme / N_TRIALS
print(f"p-value = {p_value:.4f}  ({count_extreme}/{N_TRIALS} shuffles as extreme as observed)")

# Interpretation: the p-value is the probability that PURE CHANCE (random
# assignment with no real effect) produces a difference this large.
#   small p  (< 0.05): chance rarely does this -> evidence the activities differ
#   large p (>= 0.05): chance does this often  -> observed difference is unremarkable
# It is NOT the probability that H0 is true.

experience = pd.read_csv("background.csv", names=['id', 'experience'])
combined = pd.merge(data, experience, on="id")


for level in ['less', 'average', 'more']:
    subset = combined[combined['experience'] == level]

    activity1 = subset[subset['activity'] == 'activity1']
    activity2 = subset[subset['activity'] == 'activity2']

    obs_mean1 = activity1['outcome'].mean()
    obs_mean2 = activity2['outcome'].mean()

    diff = obs_mean1 - obs_mean2

    n1 = len(activity1)
    n2 = len(activity2)

    outcome = subset['outcome']
    total = 0
    for x in range(10000):
        shuffled = outcome.sample(frac=1).reset_index(drop=True)
        fg1 = shuffled[:n1]
        fg2 = shuffled[n1:]
        fmean1 = fg1.mean()
        fmean2 = fg2.mean()
        fdiff = fmean1 - fmean2
        if abs(fdiff) >= abs(diff):
            total += 1

    print(f"{level}: n1={n1}, n2={n2}, diff of means = {diff:.3f}, p = {total / 10000}")


    