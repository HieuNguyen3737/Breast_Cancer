import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';
import '../services/tflite_service.dart';
import 'prediction_result.dart';

class CameraCaptureScreen extends StatefulWidget {
  const CameraCaptureScreen({super.key});

  @override
  State<CameraCaptureScreen> createState() => _CameraCaptureScreenState();
}

class _CameraCaptureScreenState extends State<CameraCaptureScreen> {
  CameraController? _controller;
  List<CameraDescription>? _cameras;
  bool _initializing = true;
  bool _countingDown = false;
  int _count = 3;
  bool _processing = false;

  @override
  void initState() {
    super.initState();
    _initCameras();
  }

  Future<void> _initCameras() async {
    debugPrint('[CameraCapture] _initCameras start');
    // Request camera permission at runtime
    final status = await Permission.camera.request();
    debugPrint('[CameraCapture] permission status: $status');
    if (!status.isGranted) {
      if (status.isPermanentlyDenied) {
        debugPrint('[CameraCapture] permission permanently denied');
        // Tell user to open settings
        if (!mounted) return;
        await showDialog<void>(
          context: context,
          builder: (c) => AlertDialog(
            title: const Text('Quyền Camera bị từ chối'),
            content: const Text('Ứng dụng cần quyền camera để chụp ảnh. Vui lòng bật quyền trong cài đặt ứng dụng.'),
            actions: [
              TextButton(onPressed: () => Navigator.of(c).pop(), child: const Text('Hủy')),
              TextButton(onPressed: () { openAppSettings(); Navigator.of(c).pop(); }, child: const Text('Mở cài đặt')),
            ],
          ),
        );
        if (mounted) Navigator.pop(context); // go back
        return;
      } else {
        debugPrint('[CameraCapture] permission denied (not permanent)');
        if (!mounted) return;
        await showDialog<void>(
          context: context,
          builder: (c) => AlertDialog(
            title: const Text('Quyền camera bị từ chối'),
            content: const Text('Ứng dụng cần quyền camera để chụp ảnh. Vui lòng cho phép quyền.'),
            actions: [
              TextButton(onPressed: () => Navigator.of(c).pop(), child: const Text('OK')),
            ],
          ),
        );
        if (mounted) Navigator.pop(context);
        return;
      }
    }
    try {
      debugPrint('[CameraCapture] starting availableCameras attempts');
      // availableCameras can fail intermittently on some emulators/devices
      // Retry a few times with short backoff to reduce 'channel-error' occurrences.
      const attempts = 3;
      const delays = [Duration(milliseconds: 300), Duration(milliseconds: 700), Duration(seconds: 1)];
      dynamic lastError;
      for (int i = 0; i < attempts; i++) {
        try {
          debugPrint('[CameraCapture] availableCameras attempt ${i+1}');
           _cameras = await availableCameras();
           lastError = null;
           break;
         } catch (e) {
          debugPrint('[CameraCapture] availableCameras failed attempt ${i+1}: $e');
           lastError = e;
           await Future.delayed(delays[i]);
         }
       }
       if (_cameras == null || _cameras!.isEmpty) {
        debugPrint('[CameraCapture] no cameras found after attempts, throwing');
         throw lastError ?? Exception('No cameras found');
       }
       final back = _cameras!.firstWhere(
         (c) => c.lensDirection == CameraLensDirection.back,
         orElse: () => _cameras!.first,
       );
      debugPrint('[CameraCapture] selected camera: ${back.name} ${back.lensDirection}');
       _controller = CameraController(back, ResolutionPreset.high, enableAudio: false);
      debugPrint('[CameraCapture] created CameraController, calling initialize()');
      try {
        await _controller!.initialize().timeout(const Duration(seconds: 7));
        debugPrint('[CameraCapture] controller initialized');
      } on TimeoutException catch (te) {
        debugPrint('[CameraCapture] controller.initialize() timed out: $te');
        throw Exception('Camera initialize timed out');
      }
       if (!mounted) return;
       setState(() => _initializing = false);
     } catch (e) {
       debugPrint('[CameraCapture] init error: $e');
       if (mounted) {
         String message = 'Không thể khởi tạo camera: $e';
         if (e is CameraException) {
           message = 'Không thể khởi tạo camera: ${e.code} - ${e.description}';
         }
        // Show helpful dialog with emulator/device guidance
        await showDialog<void>(
          context: context,
          builder: (c) => AlertDialog(
            title: const Text('Không thể khởi tạo camera'),
            content: Text(
              '$message\n\nGợi ý: Nếu bạn đang dùng emulator, hãy bật camera trong AVD (Settings → Camera → Emulated/ Webcam).\nHoặc thử chạy trên thiết bị thật với camera hoạt động.\nBạn cũng có thể dùng nút "Upload ảnh" để chọn ảnh từ thư viện.',
            ),
            actions: [
              TextButton(onPressed: () => Navigator.of(c).pop(), child: const Text('OK')),
              TextButton(onPressed: () { Navigator.of(c).pop(); Navigator.of(context).pop('use_gallery'); }, child: const Text('Upload ảnh')),
            ],
          ),
        );
        debugPrint('[CameraCapture] showing camera error dialog and exiting screen');
        Navigator.pop(context);
       }
     }
   }

  @override
  void dispose() {
    _controller?.dispose();
    super.dispose();
  }

  Future<void> _startCountdownAndCapture() async {
    if (_controller == null || !_controller!.value.isInitialized) return;
    setState(() {
      _countingDown = true;
      _count = 3;
    });
    for (int i = 3; i > 0; i--) {
      if (!mounted) return;
      setState(() => _count = i);
      await Future.delayed(const Duration(seconds: 1));
    }
    setState(() => _countingDown = false);
    await _captureAndPredict();
  }

  Future<void> _captureAndPredict() async {
    if (_controller == null || !_controller!.value.isInitialized) return;
    setState(() => _processing = true);
    try {
      debugPrint('[CameraCapture] captureAndPredict: taking picture');
       final XFile file = await _controller!.takePicture();
      debugPrint('[CameraCapture] picture taken: ${file.path}');
       final f = File(file.path);

       // Ensure model loaded and run inference
      debugPrint('[CameraCapture] loading model');
       await TFLiteService.loadModel();
      debugPrint('[CameraCapture] model loaded, running predict');
       final result = await TFLiteService.predictFromImage(f);
      debugPrint('[CameraCapture] predict returned: $result');

       if (!mounted) return;
       // Navigate to prediction result screen
       Navigator.pushReplacement(
         context,
         MaterialPageRoute(
           builder: (_) => PredictionResultScreen(imageFile: f, resultMap: result),
         ),
       );
     } catch (e) {
      debugPrint('[CameraCapture] capture/predict error: $e');
       if (mounted) {
         ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Lỗi khi chụp hoặc suy luận: $e')));
       }
     } finally {
       if (mounted) setState(() => _processing = false);
     }
   }

  Widget _buildOverlay() {
    // a centered 3:2 rectangle frame for guidance
    return IgnorePointer(
      child: Center(
        child: AspectRatio(
          aspectRatio: 3 / 2,
          child: Container(
            decoration: BoxDecoration(
              border: Border.all(color: Colors.white.withOpacity(0.9), width: 3),
              borderRadius: BorderRadius.circular(8),
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Chụp ảnh - Hướng dẫn chống rung')),
      body: _initializing
          ? const Center(child: CircularProgressIndicator())
          : Stack(
              children: [
                CameraPreview(_controller!),
                _buildOverlay(),
                Positioned(
                  left: 12,
                  right: 12,
                  bottom: 24,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Card(
                        color: Colors.black45,
                        child: Padding(
                          padding: const EdgeInsets.all(8.0),
                          child: Text(
                            'Hướng dẫn: Giữ máy ổn định, căn ảnh vào khung màu trắng. Ấn nút chụp để bắt đầu đếm ngược 3s.',
                            style: const TextStyle(color: Colors.white),
                            textAlign: TextAlign.center,
                          ),
                        ),
                      ),
                      const SizedBox(height: 8),
                      if (_countingDown) ...[
                        CircleAvatar(
                          radius: 28,
                          backgroundColor: Colors.black54,
                          child: Text('$_count', style: const TextStyle(fontSize: 28, color: Colors.white)),
                        ),
                        const SizedBox(height: 8),
                        const Text('Đang chụp... Giữ im máy', style: TextStyle(color: Colors.white)),
                      ] else if (_processing) ...[
                        const CircularProgressIndicator(),
                        const SizedBox(height: 8),
                        const Text('Đang xử lý ảnh...', style: TextStyle(color: Colors.white)),
                      ] else ...[
                        Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            ElevatedButton.icon(
                              style: ElevatedButton.styleFrom(shape: const StadiumBorder(), backgroundColor: Colors.white70, foregroundColor: Colors.black),
                              onPressed: _startCountdownAndCapture,
                              icon: const Icon(Icons.camera_alt),
                              label: const Text('Chụp ảnh'),
                            ),
                            const SizedBox(width: 12),
                            ElevatedButton.icon(
                              style: ElevatedButton.styleFrom(shape: const StadiumBorder(), backgroundColor: Colors.black45),
                              onPressed: () => Navigator.pop(context),
                              icon: const Icon(Icons.close),
                              label: const Text('Hủy'),
                            ),
                          ],
                        ),
                      ]
                    ],
                  ),
                ),
              ],
            ),
    );
  }
}
