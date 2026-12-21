"""Shared colors for the TAD maps and blood diagnostic groups."""
from matplotlib.colors import LinearSegmentedColormap


# Figure 7 colors and symbols are kept consistent across shared cohorts.
COHORT={'Control':'#4d9c65','ALL':'#49629d','AML':'#bd4a37','CNS':'#855494','External':'#d69936'}
LINK=LinearSegmentedColormap.from_list('linkage',['#14006c','#5065cf','#ffffff','#ff3830','#850000'],257)
