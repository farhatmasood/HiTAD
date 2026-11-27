"""
HiTAD: Hierarchical Two-Stage Attention Detection for Spinal Disorders
======================================================================

A two-stage hierarchical object detection framework for 6-class
multi-label spinal disorder identification (DDD, IVD_n, SS, SP, LDB, TDB)
on mid-sagittal lumbar MRI, with optional grading metadata helpers.

Modules:
    models   - Network architectures (HiTAD V1, V2, V3.3)
    data     - Dataset loaders and augmentation pipelines
    losses   - Detection and refinement loss functions
    utils    - Metrics, decoding, and visualization utilities
"""

__version__ = "1.0.0"
__author__ = "HiTAD Research Team"
