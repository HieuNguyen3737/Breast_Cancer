import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../services/mock_storage.dart';
import '../services/tflite_service.dart';

class PatientFormScreen extends StatefulWidget {
  const PatientFormScreen({super.key});

  @override
  State<PatientFormScreen> createState() => _PatientFormScreenState();
}

class _PatientFormScreenState extends State<PatientFormScreen> {
  final _formKey = GlobalKey<FormState>();
  final _nameCtl = TextEditingController();
  final _ageCtl = TextEditingController();
  final _massCtl = TextEditingController();

  bool _modelLoaded = false;
  File? _pickedImage;

  @override
  void dispose() {
    _nameCtl.dispose();
    _ageCtl.dispose();
    _massCtl.dispose();
    super.dispose();
  }

  Future<void> _loadModelIfNeeded() async {
    if (!_modelLoaded) {
      await TFLiteService.loadModel();
      _modelLoaded = true;
    }
  }

  Future<void> _pickImage() async {
    final picker = ImagePicker();
    final x = await picker.pickImage(source: ImageSource.gallery, maxWidth: 1024);
    if (x != null) {
      setState(() {
        _pickedImage = File(x.path);
      });
    }
  }

  Future<void> submit() async {
    if (!_formKey.currentState!.validate()) return;
    if (_pickedImage == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Vui lòng chọn ảnh mammogram')),
      );
      return;
    }

    await _loadModelIfNeeded();

    // Gọi suy luận trên ảnh
    final res = await TFLiteService.predictFromImage(
      _pickedImage!,
      thresholdForBinary: 0.31, // nếu model nhị phân & bạn có ngưỡng
    );

    // Tạo chuỗi kết quả để lưu (tuỳ thuộc model binary hay multiclass)
    String predictedResult;
    if (res.containsKey('decision')) {
      // binary
      predictedResult =
      "Decision: ${res['decision']}, p(malignant)=${(res['prob'] as double).toStringAsFixed(3)}";
    } else {
      // multiclass
      final label = res['label'] as String? ?? 'Unknown';
      final probs = (res['probs'] as List<double>?)
          ?.map((v) => v.toStringAsFixed(3))
          .toList()
          .join(', ') ??
          '';
      predictedResult = "Label: $label  |  probs: [$probs]";
    }

    final features = {
      'age': int.tryParse(_ageCtl.text) ?? 0,
      'mass': double.tryParse(_massCtl.text) ?? 0.0,
    };

    MockStorage.instance.addRecord(
      patientName: _nameCtl.text.trim(),
      features: features,               // chỉ là metadata
      predictedResult: predictedResult, // kết quả thực từ model ảnh
    );

    if (mounted) Navigator.pop(context);
  }

  @override
  Widget build(BuildContext context) {
    final img = _pickedImage;
    return Scaffold(
      appBar: AppBar(title: const Text('Tạo đánh giá mới')),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Form(
          key: _formKey,
          child: ListView(
            children: [
              TextFormField(
                controller: _nameCtl,
                decoration: const InputDecoration(labelText: 'Tên bệnh nhân'),
                validator: (v) => (v == null || v.trim().isEmpty) ? 'Bắt buộc' : null,
              ),
              TextFormField(
                controller: _ageCtl,
                decoration: const InputDecoration(labelText: 'Tuổi'),
                keyboardType: TextInputType.number,
                validator: (v) => (v == null || int.tryParse(v) == null) ? 'Nhập tuổi hợp lệ' : null,
              ),
              TextFormField(
                controller: _massCtl,
                decoration: const InputDecoration(labelText: 'Kích thước khối u (tuỳ chọn)'),
                keyboardType: const TextInputType.numberWithOptions(decimal: true),
              ),
              const SizedBox(height: 16),
              Row(
                children: [
                  ElevatedButton.icon(
                    onPressed: _pickImage,
                    icon: const Icon(Icons.image),
                    label: const Text('Chọn ảnh'),
                  ),
                  const SizedBox(width: 12),
                  if (img != null)
                    Expanded(
                      child: Text(
                        img.path.split(Platform.pathSeparator).last,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                ],
              ),
              const SizedBox(height: 8),
              if (img != null)
                ClipRRect(
                  borderRadius: BorderRadius.circular(8),
                  child: Image.file(img, height: 200, fit: BoxFit.cover),
                ),
              const SizedBox(height: 24),
              ElevatedButton(
                onPressed: submit,
                child: const Text('Gửi đánh giá'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
