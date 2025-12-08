import 'dart:io';
import 'dart:typed_data';
import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as im;

class TFLiteService {
  // Legacy single model support (for backward compatibility)
  static Interpreter? _interpreter;
  static late List<int> _inShape;   // [1,H,W,3]
  static late List<int> _outShape;  // [1,1] (binary) hoặc [1,3] (multiclass)
  static late TensorType _inType;   // thường float32
  static late TensorType _outType;

  // New two-model architecture
  static Interpreter? _embeddingModel;  // MobileNetV3 for 128D embeddings
  static Interpreter? _mlpModel;         // MLP for 3-class classification
  static List<int>? _embInShape;     // Input shape for embedding model
  static List<int>? _embOutShape;    // Output shape for embedding model [1, 128]
  static List<int>? _mlpInShape;     // Input shape for MLP [1, 128]
  static List<int>? _mlpOutShape;    // Output shape for MLP [1, 3]
  // Optional mask indices (select subset of embedding dims)
  static List<int>? _maskIndices;

  // Nhãn đa lớp (nếu model là softmax). Đảm bảo thứ tự khớp khi train.
  static List<String> _labels = ['benign', 'malignant', 'normal'];
  static double _thresholdStar = 0.5;
  
  // Config flag to determine which architecture to use
  static bool _useTwoStageModel = false;

  static Future<void> loadModel() async {
    try {
      // Load configuration first to determine which architecture to use
      Map<String, dynamic> config = {};
      try {
        final s = await rootBundle.loadString('assets/deploy_meta.json');
        config = json.decode(s) as Map<String, dynamic>;
        
        // Check if two-stage model is configured
        _useTwoStageModel = config['use_two_stage_model'] == true;
        
        if (config.containsKey('threshold_star')) {
          _thresholdStar = (config['threshold_star'] as num).toDouble();
        }
        if (config.containsKey('class_names')) {
          final names = (config['class_names'] as List).map((e) => e.toString()).toList();
          if (names.isNotEmpty) _labels = names;
        }
      } catch (e) {
        debugPrint('Could not load deploy_meta.json: $e');
      }

      if (_useTwoStageModel) {
        // Load two-stage model architecture
        await _loadTwoStageModels(config);
      } else {
        // Load legacy single model
        await _loadLegacySingleModel(config);
      }
      
      debugPrint('Model loaded successfully.');
    } catch (e) {
      debugPrint('Failed to load model: $e');
      rethrow;
    }
  }

  static Future<void> _loadLegacySingleModel(Map<String, dynamic> config) async {
    final modelPath = config['model_path'] as String? ?? 'assets/model/breast_mobilenet_patient_split.tflite';
    
    _interpreter = await Interpreter.fromAsset(
      modelPath,
      options: InterpreterOptions()..threads = 2,
    );
    final inputTensor  = _interpreter!.getInputTensor(0);
    final outputTensor = _interpreter!.getOutputTensor(0);
    _inShape  = inputTensor.shape;   // ví dụ [1,224,224,3]
    _outShape = outputTensor.shape;  // [1,1] hoặc [1,3]
    _inType   = inputTensor.type;
    _outType  = outputTensor.type;

    debugPrint('--- Legacy Model Details ---');
    debugPrint('Input  : shape=$_inShape type=$_inType');
    debugPrint('Output : shape=$_outShape type=$_outType');
    debugPrint('----------------------------');
  }

  static Future<void> _loadTwoStageModels(Map<String, dynamic> config) async {
    // Load MobileNetV3 embedding model
    final embeddingPath = config['embedding_model_path'] as String? ?? 'assets/model/mobilenetv3_embedding.tflite';
    _embeddingModel = await Interpreter.fromAsset(
      embeddingPath,
      options: InterpreterOptions()..threads = 2,
    );
    final embInTensor  = _embeddingModel!.getInputTensor(0);
    final embOutTensor = _embeddingModel!.getOutputTensor(0);
    _embInShape  = embInTensor.shape;   // e.g., [1, 224, 224, 3]
    _embOutShape = embOutTensor.shape;  // e.g., [1, 128]
    
    // Load MLP classification model
    final mlpPath = config['mlp_model_path'] as String? ?? 'assets/model/mlp_classifier.tflite';
    _mlpModel = await Interpreter.fromAsset(
      mlpPath,
      options: InterpreterOptions()..threads = 2,
    );
    final mlpInTensor  = _mlpModel!.getInputTensor(0);
    final mlpOutTensor = _mlpModel!.getOutputTensor(0);
    _mlpInShape  = mlpInTensor.shape;   // e.g., [1, 128]
    _mlpOutShape = mlpOutTensor.shape;  // e.g., [1, 3]

    // Try load optional mask_indices.json and labels.json from assets if present
    try {
      final maskStr = await rootBundle.loadString('assets/model/mask_indices.json');
      final maskJson = json.decode(maskStr) as List<dynamic>;
      _maskIndices = maskJson.map((e) => (e as num).toInt()).toList();
      debugPrint('Loaded mask_indices.json (${_maskIndices!.length} indices)');
    } catch (e) {
      debugPrint('No mask_indices.json found or failed to parse: $e');
      _maskIndices = null;
    }

    try {
      final labelsStr = await rootBundle.loadString('assets/model/labels.json');
      final labelsJson = json.decode(labelsStr) as List<dynamic>;
      final names = labelsJson.map((e) => e.toString()).toList();
      if (names.isNotEmpty) _labels = names;
      debugPrint('Loaded labels.json with ${_labels.length} classes');
    } catch (e) {
      debugPrint('No labels.json found or failed to parse: $e');
    }

    debugPrint('--- Two-Stage Model Details ---');
    debugPrint('Embedding Model:');
    debugPrint('  Input  : shape=$_embInShape');
    debugPrint('  Output : shape=$_embOutShape (embeddings)');
    debugPrint('MLP Model:');
    debugPrint('  Input  : shape=$_mlpInShape');
    debugPrint('  Output : shape=$_mlpOutShape (3 classes)');
    debugPrint('--------------------------------');
  }

  /// Dự đoán từ file ảnh (PNG/JPG).
  /// - Binary → {'prob': double, 'threshold': double, 'decision': 'Positive/Negative'}
  /// - Multiclass → {'probs': List<double>, 'label': String}
  static Future<Map<String, dynamic>> predictFromImage(
      File file, {
        double? thresholdForBinary, // ví dụ: 0.31
      }) async {
    if (_useTwoStageModel) {
      return _predictTwoStage(file);
    } else {
      return _predictLegacy(file, thresholdForBinary: thresholdForBinary);
    }
  }

  /// Generate human-friendly labels and recommendations from class label
  static Map<String, String> _generateHumanReadableResult(String label) {
    String humanLabel;
    String recommendation;
    
    if (label.toLowerCase().contains('malign')) {
      humanLabel = 'Có dấu hiệu nghi ngờ ác tính (Malignant)';
      recommendation = 'Kết quả cho thấy khả năng ác tính. Khuyến nghị: khám chuyên khoa và xét nghiệm bổ sung.';
    } else if (label.toLowerCase().contains('benign')) {
      humanLabel = 'Khối có khả năng là lành tính (Benign)';
      recommendation = 'Kết quả cho thấy khả năng lành tính. Nếu không có triệu chứng, theo dõi định kỳ; nếu băn khoăn, hỏi ý kiến bác sĩ.';
    } else if (label.toLowerCase().contains('normal')) {
      humanLabel = 'Bình thường (Không phát hiện bất thường rõ rệt)';
      recommendation = 'Không thấy bất thường rõ rệt trên ảnh. Nếu có triệu chứng lâm sàng, hãy khám bác sĩ.';
    } else {
      humanLabel = label;
      recommendation = 'Kết quả cần được chuyên gia xem xét.';
    }
    
    return {
      'human_label': humanLabel,
      'recommendation': recommendation,
    };
  }

  /// Two-stage prediction: Extract embeddings → Classify
  static Future<Map<String, dynamic>> _predictTwoStage(File file) async {
    if (_embeddingModel == null || _mlpModel == null) {
      await loadModel();
    }
    
    // Ensure models are loaded and shapes are initialized
    if (_embeddingModel == null || _mlpModel == null || 
        _embInShape == null || _embOutShape == null || 
        _mlpInShape == null || _mlpOutShape == null) {
      return {'error': 'Two-stage models not properly loaded'};
    }

    try {
      // Stage 1: Extract 128D embeddings using MobileNetV3
      final h = _embInShape![1], w = _embInShape![2];
      final img = await _decodeToRgb(file);
      final resized = im.copyResize(
        img, width: w, height: h, interpolation: im.Interpolation.linear,
      );

      // Normalize image for embedding model
      final inputTensor = _toMinusOneToOneNHWC(resized);

      // Build nested input structure [1, h, w, 3] - required by TFLite API
      // Note: TFLite interpreter.run() requires nested List structure, not flat arrays
      final List<List<List<List<double>>>> embInput = List.generate(
        1, (_) => List.generate(h, (_) => List.generate(w, (_) => List.filled(3, 0.0)))
      );
      for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
          for (int c = 0; c < 3; c++) {
            final idx = (y * w + x) * 3 + c;
            embInput[0][y][x][c] = inputTensor[idx];
          }
        }
      }

      // Get embeddings [1, 128]
      final embeddingSize = _embOutShape![1];
      final List<List<double>> embeddings = List.generate(1, (_) => List.filled(embeddingSize, 0.0));
      
      _embeddingModel!.run(embInput, embeddings);
      debugPrint('Extracted embeddings: ${embeddings[0].take(5)}... (${embeddings[0].length} dims)');

      // Stage 2: Classify embeddings using MLP
      final numClasses = _mlpOutShape![1];
      final List<List<double>> mlpOutput = List.generate(1, (_) => List.filled(numClasses, 0.0));
      
      // Prepare input for MLP: apply mask if present and expected by MLP input
      List<double> mlpInputVec;
      final embeddingVec = embeddings[0];
      final expectedMlpIn = _mlpInShape![1];
      if (_maskIndices != null && _maskIndices!.length == expectedMlpIn) {
        mlpInputVec = List<double>.filled(_maskIndices!.length, 0.0);
        for (int i = 0; i < _maskIndices!.length; i++) {
          final idx = _maskIndices![i];
          mlpInputVec[i] = (idx < embeddingVec.length) ? embeddingVec[idx] : 0.0;
        }
      } else if (embeddingVec.length == expectedMlpIn) {
        // No mask needed, embedding size equals MLP input
        mlpInputVec = List<double>.from(embeddingVec);
      } else {
        // Size mismatch -> attempt to adapt: if mask exists but length mismatch, try to use mask if shorter than embedding and pad/truncate
        if (_maskIndices != null) {
          mlpInputVec = List<double>.filled(_maskIndices!.length, 0.0);
          for (int i = 0; i < _maskIndices!.length && i < mlpInputVec.length; i++) {
            final idx = _maskIndices![i];
            mlpInputVec[i] = (idx < embeddingVec.length) ? embeddingVec[idx] : 0.0;
          }
          // if still doesn't match expectedMlpIn, pad or truncate
          if (mlpInputVec.length != expectedMlpIn) {
            if (mlpInputVec.length > expectedMlpIn) {
              mlpInputVec = mlpInputVec.sublist(0, expectedMlpIn);
            } else {
              final padded = List<double>.filled(expectedMlpIn, 0.0);
              for (int i = 0; i < mlpInputVec.length && i < expectedMlpIn; i++) padded[i] = mlpInputVec[i];
              mlpInputVec = padded;
            }
          }
        } else {
          // No mask and sizes differ: try to pad/truncate embedding to expected size
          if (embeddingVec.length > expectedMlpIn) {
            mlpInputVec = embeddingVec.sublist(0, expectedMlpIn);
          } else {
            final padded = List<double>.filled(expectedMlpIn, 0.0);
            for (int i = 0; i < embeddingVec.length && i < expectedMlpIn; i++) padded[i] = embeddingVec[i];
            mlpInputVec = padded;
          }
        }
      }

      final mlpInput = [mlpInputVec];
      _mlpModel!.run(mlpInput, mlpOutput);

      final probsRaw = mlpOutput.first.cast<double>();
      // safe softmax helper
      List<double> softmax(List<double> xs) {
        if (xs.isEmpty) return xs;
        final m = xs.reduce((a, b) => a > b ? a : b);
        final exps = xs.map((v) => math.exp(v - m)).toList();
        final s = exps.reduce((a, b) => a + b);
        return exps.map((e) => e / s).toList();
      }

      final probs = softmax(probsRaw);

      // Find best class on softmaxed probs
      int argmax = 0;
      double best = probs[0];
      for (int i = 1; i < probs.length; i++) {
        if (probs[i] > best) {
          best = probs[i];
          argmax = i;
        }
      }

      final label = (argmax < _labels.length) ? _labels[argmax] : 'unknown';

      // Generate human-friendly results
      final humanResults = _generateHumanReadableResult(label);
      final disclaimer = 'Mô tả trên chỉ là kết quả model hỗ trợ chẩn đoán, không thay thế ý kiến bác sĩ.';
      
      try {
        final sumRaw = probsRaw.fold(0.0, (a, b) => a + b);
        debugPrint('MLP raw output (two-stage): ${probsRaw.map((v) => v.toStringAsFixed(6)).toList()} (sum=$sumRaw)');
        debugPrint('MLP softmax probs (two-stage): ${probs.map((v) => (v*100).toStringAsFixed(2)).toList()}% (sum=${probs.fold(0.0,(a,b)=>a+b)})');
      } catch (_) {}

      return {
        'probs': probs, // softmaxed
        'probs_raw': probsRaw,
        'label': label,
        'human_label': humanResults['human_label']!,
        'best_confidence': best,
        'recommendation': humanResults['recommendation']!,
        'disclaimer': disclaimer,
        'model_type': 'two_stage',
        'embeddings': embeddings[0], // Include embeddings for reference
      };
    } catch (e) {
      debugPrint('Error in two-stage prediction: $e');
      return {'error': 'Two-stage inference failed: $e'};
    }
  }

  /// Legacy single-model prediction
  static Future<Map<String, dynamic>> _predictLegacy(
      File file, {
        double? thresholdForBinary,
      }) async {
    if (_interpreter == null) await loadModel();

    // 1) Decode + resize đúng kích thước input
    final h = _inShape[1], w = _inShape[2];
    final img = await _decodeToRgb(file);
    final resized = im.copyResize(
      img, width: w, height: h, interpolation: im.Interpolation.linear,
    );

    // 2) Chuẩn hoá [-1, 1] như lúc train (Rescaling(1/127.5, offset=-1))
    final inputTensor = _toMinusOneToOneNHWC(resized); // Float32List size = H*W*3

    // 3) Build nested input structure [1, h, w, 3] from flat Float32List
    // Note: TFLite interpreter.run() requires nested List structure per API design
    final List<List<List<List<double>>>> inp = List.generate(1, (_) => List.generate(h, (_) => List.generate(w, (_) => List.filled(3, 0.0))));
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        for (int c = 0; c < 3; c++) {
          final idx = (y * w + x) * 3 + c;
          inp[0][y][x][c] = inputTensor[idx];
        }
      }
    }

    // Output buffer shape [1, K]
    final List<List<double>> out = List.generate(_outShape[0], (_) => List.filled(_outShape[1], 0.0));

    try {
      _interpreter!.run(inp, out);
    } catch (e) {
      debugPrint('Error running model: $e');
      return {'error': 'Inference failed'};
    }

    final probsRaw = out.first.cast<double>();

    if (_outShape[1] == 1) {
      // Nhị phân
      final p = probsRaw.first;
      final thr = thresholdForBinary ?? _thresholdStar; // or provided value
      final bool isMalignant = p >= thr;
      final label = isMalignant ? 'malignant' : 'non_malignant';
      final humanLabel = isMalignant
          ? 'Có dấu hiệu nghi ngờ ác tính (Malignant)'
          : 'Không thấy dấu hiệu ác tính (Có thể là lành tính hoặc bình thường)';
      final recommendation = isMalignant
          ? 'Kết quả mô hình cho thấy khả năng ác tính. Khuyến nghị: đặt lịch khám chuyên khoa ngay, thực hiện kiểm tra bổ sung (chẩn đoán hình ảnh chuyên sâu và sinh thiết theo chỉ định của bác sĩ).'
          : 'Kết quả mô hình không cho thấy dấu hiệu ác tính cao. Tuy nhiên, nếu có triệu chứng hoặc nghi ngờ, hãy tham khảo bác sĩ để được đánh giá lâm sàng.';
      final disclaimer = 'Mô tả trên chỉ là kết quả model hỗ trợ chẩn đoán, không thay thế ý kiến bác sĩ.';
      return {
        'prob': p,
        'confidence': p,
        'threshold': thr,
        'decision': isMalignant ? 'Positive' : 'Negative',
        'label': label,
        'human_label': humanLabel,
        'recommendation': recommendation,
        'disclaimer': disclaimer,
        'model_type': 'legacy_binary',
      };
    } else {
      // Đa lớp: compute softmax on raw outputs
      List<double> softmax(List<double> xs) {
        if (xs.isEmpty) return xs;
        final m = xs.reduce((a, b) => a > b ? a : b);
        final exps = xs.map((v) => math.exp(v - m)).toList();
        final s = exps.reduce((a, b) => a + b);
        return exps.map((e) => e / s).toList();
      }

      final probs = softmax(probsRaw);
      int argmax = 0; double best = probs[0];
      for (int i = 1; i < probs.length; i++) {
        if (probs[i] > best) { best = probs[i]; argmax = i; }
      }
      final label = (argmax < _labels.length) ? _labels[argmax] : 'unknown';
      // Generate human-friendly results using shared helper
      final humanResults = _generateHumanReadableResult(label);
      final disclaimer = 'Mô tả trên chỉ là kết quả model hỗ trợ chẩn đoán, không thay thế ý kiến bác sĩ.';
      return {
        'probs': probs,
        'probs_raw': probsRaw,
        'label': label,
        'human_label': humanResults['human_label']!,
        'best_confidence': best,
        'recommendation': humanResults['recommendation']!,
        'disclaimer': disclaimer,
        'model_type': 'legacy_multiclass',
      };
    }
  }

  static void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _embeddingModel?.close();
    _embeddingModel = null;
    _mlpModel?.close();
    _mlpModel = null;
    debugPrint('Interpreter(s) disposed.');
  }

  // ===== helpers (đều là static để gọi được trong static method) =====
  static Future<im.Image> _decodeToRgb(File f) async {
    final bytes = await f.readAsBytes();
    final img = im.decodeImage(bytes);
    if (img == null) {
      throw Exception('Cannot decode image');
    }
    // Không cần chuyển kênh: getRed/getGreen/getBlue vẫn đọc đúng với ảnh xám.
    return img;
  }

  static Float32List _toMinusOneToOneNHWC(im.Image img) {
    final w = img.width, h = img.height;
    // Lấy bytes theo thứ tự RGB (Uint8List)
    final bytes = img.getBytes(order: im.ChannelOrder.rgb);
    final out = Float32List(w * h * 3);
    for (int i = 0; i < bytes.length; i++) {
      out[i] = (bytes[i] / 127.5) - 1.0;
    }
    return out;
  }
}
