"""wnv (weighted network voting): strategic voting on weighted social networks.

COMSOC 2026, group 2. The modules are being added step by step; see the README for the status.

    types      conventions shared by all modules (profiles, weight matrices, random streams)
    graphs     who can observe whom: network topologies, incl. the Tsang & Larson graphs
    weights    how often: edge weights W[i, j] = P(i observes j's ballot in a round)
"""

__version__ = "0.1.0"
