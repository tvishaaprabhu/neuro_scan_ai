# NeuroScan AI

Brain tumor detection and classification from MRI scans, built to help radiologists work faster in hospitals that don't have enough of them. It classifies a scan, shows what the model based its prediction on, and outlines and measures the tumor.

🔗 **[Live app](https://neuro-scan-ai-final.streamlit.app/)** · MedSAM backend: [`neuro_scan_ai_backend`](https://github.com/tvishaaprabhu/neuro_scan_ai_backend)

Built during my research internship with Dr. Deeptarup Biswas at Boston Children's Hospital. Awarded a CREST Gold Award (2026).

## What it does

- **Classifies** each MRI scan as glioma, meningioma, pituitary tumor or no tumor, using a custom CNN (`BrainTumorCNN`) written in PyTorch
- **Explains** each prediction with a Grad-CAM heatmap showing which part of the scan the model focused on
- **Segments** the tumor with MedSAM from a box the user draws, falling back to Otsu thresholding if the backend is unavailable
- **Measures** tumor area, width, height and max diameter, in mm when the DICOM file has pixel spacing
- **Reads** JPG, PNG, DICOM and NIfTI files, with a slice scroller for multi-slice scans

## Results

- **98.27% test accuracy** across the four classes
- Trained on over 21,000 MRI scans from combined public Kaggle brain tumor datasets

## Design notes

- MedSAM kept crashing the Streamlit Cloud app. The cause was the platform's memory limit, not a bug in the app, so MedSAM runs as a separate service on Render and the app falls back to Otsu thresholding when that service is asleep.
- The tool is meant to support a radiologist's judgment, not replace it.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit app: upload, classification, Grad-CAM, segmentation and measurements |
| `model.py` | The `BrainTumorCNN` architecture |
| `train.py` | Training script |
| `predict.py` | Loads the trained model, preprocesses scans and runs predictions for the app |
| `brain_tumor_detector.pt` | Trained weights (stored with Git LFS) |

## Running locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Built with

Python · PyTorch · Streamlit · OpenCV · pydicom · nibabel · MedSAM · Render
