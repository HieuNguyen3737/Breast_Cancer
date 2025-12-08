# 📋 Quick Start Checklist

Use this checklist to get started with the new two-stage model architecture.

## Choose Your Path

### Path A: Continue Using Existing Single Model ✅
**Current Status: Active and Working**

- [ ] No action needed!
- [ ] App works with existing `breast_mobilenet_patient_split.tflite`
- [ ] Configuration is already set correctly
- [ ] You can continue using the app as before

**Next Steps**: None required unless you want to upgrade to two-stage architecture.

---

### Path B: Migrate to Two-Stage Architecture 🚀
**Status: Ready for Your Models**

#### Step 1: Understand the Architecture
- [ ] Read [README.md](README.md) - Overview and concepts
- [ ] Review [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) - Complete details
- [ ] Check [CLASS_ORDER_CHANGE.md](CLASS_ORDER_CHANGE.md) - Important class order info

#### Step 2: Prepare Your Training Environment
- [ ] Set up Python with TensorFlow 2.x
- [ ] Install required packages: `tensorflow`, `numpy`, `pillow`
- [ ] Prepare your dataset with labels (benign, malignant, normal)
- [ ] Verify dataset quality and balance

#### Step 3: Train Embedding Model
- [ ] Follow [MODEL_GUIDE.md](MODEL_GUIDE.md) Section 1: Embedding Model
- [ ] Or use [MIGRATION_GUIDE_VI.md](MIGRATION_GUIDE_VI.md) Bước 2 (Vietnamese)
- [ ] Train MobileNetV3 model for 128D embeddings
- [ ] Verify model with test images
- [ ] Convert to TFLite format
- [ ] Save as `mobilenetv3_embedding.tflite`

#### Step 4: Extract Embeddings
- [ ] Use trained embedding model to extract features from all images
- [ ] Save embeddings with corresponding labels
- [ ] Verify embedding dimensions (should be 128)
- [ ] Check for any NaN or infinity values

#### Step 5: Train MLP Classifier
- [ ] Follow [MODEL_GUIDE.md](MODEL_GUIDE.md) Section 2: MLP Classifier
- [ ] Or use [MIGRATION_GUIDE_VI.md](MIGRATION_GUIDE_VI.md) Bước 4 (Vietnamese)
- [ ] Train MLP on extracted embeddings
- [ ] Verify accuracy and class balance
- [ ] Convert to TFLite format
- [ ] Save as `mlp_classifier.tflite`

#### Step 6: Verify Models in Python
- [ ] Test embedding extraction with sample images
- [ ] Test MLP classification with sample embeddings
- [ ] Verify end-to-end pipeline in Python
- [ ] Confirm class order matches configuration
- [ ] Check output shapes: embedding [1, 128], MLP [1, 3]

#### Step 7: Add Models to App
- [ ] Copy `mobilenetv3_embedding.tflite` to `assets/model/`
- [ ] Copy `mlp_classifier.tflite` to `assets/model/`
- [ ] Verify file sizes (< 10MB total recommended)

#### Step 8: Update Configuration
- [ ] Open `assets/deploy_meta.json`
- [ ] Set `"use_two_stage_model": true`
- [ ] Verify `class_names` order: `["benign", "malignant", "normal"]`
- [ ] Check `embedding_dim` is `128`
- [ ] Confirm `num_classes` is `3`
- [ ] Review [CONFIG_EXAMPLES.md](CONFIG_EXAMPLES.md) for reference

#### Step 9: Rebuild App
```bash
cd /path/to/Breast_Cancer
flutter clean
flutter pub get
flutter run
```

#### Step 10: Test in App
- [ ] Launch app on device/emulator
- [ ] Check logs for "Two-Stage Model Details" message
- [ ] Upload a test image
- [ ] Verify prediction completes successfully
- [ ] Check prediction matches Python results
- [ ] Test with multiple images
- [ ] Verify performance (< 200ms per prediction)

#### Step 11: Final Validation
- [ ] Test with benign sample → should predict benign
- [ ] Test with malignant sample → should predict malignant
- [ ] Test with normal sample → should predict normal
- [ ] Verify confidence scores are reasonable (> 60% for good predictions)
- [ ] Check UI displays results correctly

---

## Troubleshooting Checklist

### Model Loading Issues
- [ ] Check file paths in `deploy_meta.json` are correct
- [ ] Verify model files exist in `assets/model/` directory
- [ ] Confirm `pubspec.yaml` includes model files
- [ ] Check Flutter logs for specific error messages

### Wrong Predictions
- [ ] Verify class order in config matches training
- [ ] Test models in Python first
- [ ] Check image preprocessing matches training
- [ ] Verify model input/output shapes

### Performance Issues
- [ ] Check model file sizes
- [ ] Consider quantization for smaller models
- [ ] Test on real device (not just emulator)
- [ ] Monitor memory usage

### App Crashes
- [ ] Check Flutter logs: `flutter logs`
- [ ] Verify tensor shapes are correct
- [ ] Ensure enough memory available
- [ ] Test with smaller images

---

## Quick Reference

### Documentation Files
| File | Purpose | Size |
|------|---------|------|
| [README.md](README.md) | Overview and quick start | 6.2 KB |
| [MODEL_GUIDE.md](MODEL_GUIDE.md) | Training instructions | 11 KB |
| [CONFIG_EXAMPLES.md](CONFIG_EXAMPLES.md) | Configuration examples | 6.0 KB |
| [MIGRATION_GUIDE_VI.md](MIGRATION_GUIDE_VI.md) | Vietnamese guide | 11 KB |
| [CHANGELOG.md](CHANGELOG.md) | What's new | 6.6 KB |
| [CLASS_ORDER_CHANGE.md](CLASS_ORDER_CHANGE.md) | Class order info | 3.5 KB |
| [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) | Complete summary | 8.9 KB |
| [assets/model/README.md](assets/model/README.md) | Model files info | 4.0 KB |

### Configuration Quick Reference
```json
{
  "use_two_stage_model": false,  // true for new architecture
  "class_names": ["benign", "malignant", "normal"],
  "embedding_model_path": "assets/model/mobilenetv3_embedding.tflite",
  "mlp_model_path": "assets/model/mlp_classifier.tflite"
}
```

### Model Requirements
```
Embedding Model:
  Input:  [1, 224, 224, 3] float32, range [-1, 1]
  Output: [1, 128] float32

MLP Model:
  Input:  [1, 128] float32
  Output: [1, 3] float32 (softmax probabilities)
```

---

## Need Help?

1. **Start with documentation** - All guides are comprehensive
2. **Check examples** - CONFIG_EXAMPLES.md has many scenarios
3. **Vietnamese speakers** - See MIGRATION_GUIDE_VI.md
4. **Verify in Python first** - Test models before adding to app
5. **Open GitHub issue** - If stuck, create issue with details

---

## Summary

**Path A (Current)**: No action needed - app works as is ✅

**Path B (Upgrade)**: Follow 11-step checklist above 🚀

Choose your path and check off items as you complete them!

Good luck! 🎉
