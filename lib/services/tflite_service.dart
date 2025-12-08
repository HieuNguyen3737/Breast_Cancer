import 'dart:io';
import 'dart:typed_data';
import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as im;

class TFLiteService {
  static Interpreter? _interpreter;
  static late List<int> _inShape;   // [1,H,W,3]
  static late List<int> _outShape;  // [1,1] (binary) hoặc [1,3] (multiclass)
  // Use TensorType from tflite_flutter to match the interpreter API
  static late TensorType _inType;   // thường float32
  static late TensorType _outType;

  // Nhãn đa lớp (nếu model là softmax). Đảm bảo thứ tự khớp khi train.
  static List<String> _labels = ['benign', 'malignant', 'normal'];
  static double _thresholdStar = 0.5;

  static Future<void> loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset(
        // ĐƯỜNG DẪN phải khớp với pubspec.yaml
        'assets/model/breast_mobilenet_patient_split.tflite',
        options: InterpreterOptions()..threads = 2,
      );
      final inputTensor  = _interpreter!.getInputTensor(0);
      final outputTensor = _interpreter!.getOutputTensor(0);
      _inShape  = inputTensor.shape;   // ví dụ [1,224,224,3]
      _outShape = outputTensor.shape;  // [1,1] hoặc [1,3]
      // Assign TensorType directly (no invalid cast)
      _inType   = inputTensor.type;
      _outType  = outputTensor.type;

      // Try to load deploy_meta.json from assets to get threshold and labels
      try {
        final s = await rootBundle.loadString('assets/deploy_meta.json');
        final j = json.decode(s) as Map<String, dynamic>;
        if (j.containsKey('threshold_star')) {
          _thresholdStar = (j['threshold_star'] as num).toDouble();
        }
        if (j.containsKey('class_names')) {
          final names = (j['class_names'] as List).map((e) => e.toString()).toList();
          if (names.isNotEmpty) _labels = names;
        }
      } catch (e) {
        debugPrint('Could not load deploy_meta.json: $e');
      }

      debugPrint('--- Model Details ---');
      debugPrint('Input  : shape=$_inShape type=$_inType');
      debugPrint('Output : shape=$_outShape type=$_outType');
      debugPrint('---------------------');
      debugPrint('Model loaded successfully.');
    } catch (e) {
      debugPrint('Failed to load model: $e');
      rethrow;
    }
  }

  /// Dự đoán từ file ảnh (PNG/JPG).
  /// - Binary → {'prob': double, 'threshold': double, 'decision': 'Positive/Negative'}
  /// - Multiclass → {'probs': List<double>, 'label': String}
  static Future<Map<String, dynamic>> predictFromImage(
      File file, {
        double? thresholdForBinary, // ví dụ: 0.31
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

    final probs = out.first.cast<double>();

    if (_outShape[1] == 1) {
      // Nhị phân
      final p = probs.first;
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
      };
    } else {
      // Đa lớp
      int argmax = 0; double best = probs[0];
      for (int i = 1; i < probs.length; i++) {
        if (probs[i] > best) { best = probs[i]; argmax = i; }
      }
      final label = (argmax < _labels.length) ? _labels[argmax] : 'unknown';
      // human friendly mapping based on known class names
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
      final disclaimer = 'Mô tả trên chỉ là kết quả model hỗ trợ chẩn đoán, không thay thế ý kiến bác sĩ.';
      return {
        'probs': probs,
        'label': label,
        'human_label': humanLabel,
        'best_confidence': best,
        'recommendation': recommendation,
        'disclaimer': disclaimer,
      };
    }
  }

  static void dispose() {
    _interpreter?.close();
    _interpreter = null;
    debugPrint('Interpreter disposed.');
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
