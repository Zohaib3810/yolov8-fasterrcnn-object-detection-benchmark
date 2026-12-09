# Object Detection: Pretrained Inference, Bounding Box Visualization & Evaluation Metrics

---

## Overview

This repository contains a complete end-to-end object detection evaluation pipeline built in PyTorch and Ultralytics. It compares single-stage (**YOLOv8n**) and two-stage (**Faster R-CNN ResNet-50 FPN**) object detectors across a curated multi-object benchmark, implements vectorized evaluation metrics from scratch, and diagnoses common detection failure modes.

### Key Capabilities
- **Pretrained Multi-Class Inference:** Runs forward inference using `yolov8n.pt` and `fasterrcnn_resnet50_fpn` with unified COCO category alignment.
- **Threshold & NMS Sensitivity Analysis:** Sweeps confidence thresholds ($\{0.15, 0.40, 0.70\}$) and Non-Maximum Suppression IoU thresholds ($\{0.30, 0.50, 0.75\}$) to measure false-alarm filtering and duplicate box suppression.
- **Custom Vectorized Evaluation Suite:** Computes pairwise Intersection over Union (IoU), greedy TP/FP/FN matching at $\text{IoU} \ge 0.50$ and $\text{IoU} \ge 0.75$, Precision, Recall, F1-Score, 101-point interpolated Average Precision (AP), and mean Average Precision ($\text{mAP}$).
- **Automated Failure-Case Diagnostics:** Ranks test images by total error count ($\text{FP} + \text{FN}$) and renders color-coded diagnostic overlays (**Green** = True Positive, **Red** = False Positive, **Yellow** = False Negative).

---

## Repository Structure

```text
├── CV11.ipynb                                     # Main Google Colab / Jupyter Notebook
├── README.md                                      # Project documentation
├── lab11_data/
│   ├── images/                                    # 10 curated multi-object test images
│   └── labels/                                    # Ground-truth annotations in YOLO .txt format
└── outputs/
    ├── fig1_gt_vs_pred_side_by_side.png           # Side-by-side Ground Truth vs. YOLOv8n overlays
    ├── fig2_confidence_threshold_comparison.png   # Visual comparison across conf ∈ {0.15, 0.40, 0.70}
    ├── fig3_pr_curves_and_detector_comparison.png # Precision–Recall curves & mAP comparison chart
    ├── fig4_failure_case_analysis.png             # TP / FP / FN diagnostic overlays on top error cases
    ├── matrix1_conf_nms_grid.png                  # 3×3 Confidence vs. NMS IoU heatmap matrix
    ├── matrix2_per_class_metrics.png              # Per-class Precision, Recall, F1 & AP matrix
    ├── matrix3_detector_comparison.png              # YOLOv8n vs. Faster R-CNN latency & mAP matrix
    ├── matrix4_failure_case_ranking.png           # Top challenging images ranked by FP + FN errors
    ├── task1_threshold_nms_sweep.csv              # Raw sweep metrics across 9 threshold combinations
    ├── task2_failure_case_matrix.csv              # Image-level TP/FP/FN error breakdown
    ├── evaluation_per_class_metrics.csv           # Exported per-class metrics table
    ├── detector_comparison_summary.csv            # Exported YOLOv8n vs. Faster R-CNN summary
    └── evaluation_summary.json                    # Complete JSON evaluation report
