import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../models/prediction_record.dart';
import '../services/mock_storage.dart';
import '../services/tflite_service.dart';
import 'prediction_result.dart';
import 'camera_capture.dart';

class PatientDashboard extends StatefulWidget {
  const PatientDashboard({super.key});

  @override
  State<PatientDashboard> createState() => _PatientDashboardState();
}

class _PatientDashboardState extends State<PatientDashboard> {
  List<PredictionRecord> records = [];
  final ImagePicker _picker = ImagePicker();
  bool _busy = false;

  void load() {
    records = MockStorage.instance.getAll();
    setState(() {});
  }

  @override
  void initState() {
    super.initState();
    load();
  }

  Future<void> _handleImage(ImageSource source) async {
    try {
      final XFile? picked = await _picker.pickImage(source: source, maxWidth: 1024, maxHeight: 1024);
      if (picked == null) return;

      setState(() => _busy = true);

      final file = File(picked.path);
      // ensure model loaded
      await TFLiteService.loadModel();
      final result = await TFLiteService.predictFromImage(file);

      setState(() => _busy = false);

      // Navigate to result screen
      if (!mounted) return;
      Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => PredictionResultScreen(
            imageFile: file,
            resultMap: result,
          ),
        ),
      ).then((_) => load());
    } catch (e) {
      setState(() => _busy = false);
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Lỗi: $e')));
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Bệnh nhân'),
        actions: [
          IconButton(
            icon: const Icon(Icons.logout),
            onPressed: () => Navigator.pushReplacementNamed(context, '/'),
          )
        ],
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.all(12.0),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceEvenly,
              children: [
                ElevatedButton.icon(
                  onPressed: _busy ? null : () => _handleImage(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Upload ảnh'),
                ),
                ElevatedButton.icon(
                  onPressed: _busy ? null : () async {
                    final res = await Navigator.push(
                      context,
                      MaterialPageRoute(builder: (_) => const CameraCaptureScreen()),
                    );
                    // If camera screen suggests using gallery (camera failed), open gallery
                    if (res == 'use_gallery') {
                      await _handleImage(ImageSource.gallery);
                    }
                    // reload records after returning
                    load();
                  },
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Chụp ảnh'),
                ),
              ],
            ),
          ),
          if (_busy) const LinearProgressIndicator(),
          const Divider(),
          Expanded(
            child: records.isEmpty
                ? const Center(child: Text('Chưa có đánh giá nào.'))
                : ListView.builder(
                    itemCount: records.length,
                    itemBuilder: (c, i) {
                      final r = records[i];
                      return ListTile(
                        title: Text(r.patientName),
                        subtitle: Text('${r.predictedResult ?? "Đang xử lý"} • ${r.status.name}'),
                        trailing: Text('${r.createdAt.toLocal()}'.split(' ')[0]),
                        onTap: () => Navigator.pushNamed(context, '/detail', arguments: r.id).then((_) => load()),
                      );
                    },
                  ),
          ),
        ],
      ),
      floatingActionButton: FloatingActionButton(
        onPressed: () => Navigator.pushNamed(context, '/patient/form').then((_) => load()),
        child: const Icon(Icons.add),
        tooltip: 'Tạo đánh giá mới',
      ),
    );
  }
}
