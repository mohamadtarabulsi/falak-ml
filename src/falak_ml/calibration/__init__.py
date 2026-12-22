# SPDX-License-Identifier: SUL-1.0
"""Fit probability maps, combine forecasts and compare held-out Brier losses.

Use isotonic.fit or beta.fit with training bins. Keep validation observations
separate. Use validation.wilcoxon once on a fixed sample or use a preplanned
sequential.Boundary for repeated looks.
"""
