# Final Project: YOLOv8n vs YOLOv8n + CBAM

Full report: [Final_Project_YOLOv8n_CBAM.pdf](Final_Project_YOLOv8n_CBAM.pdf)

| Metric | YOLOv8n | YOLOv8n + CBAM |
|---|---:|---:|
| Precision | 0.618 | 0.167 |
| Recall | 0.897 | 0.167 |
| mAP@0.5 | 0.888 | 0.166 |
| mAP@0.5:0.95 | 0.631 | 0.050 |
| FPS (CPU) | 13.55 | 12.23 |
| Parameters | 3,157,200 | 3,161,078 |

COCO8 is a demonstration set (4 validation images), so these numbers do not show the general effect of CBAM.
