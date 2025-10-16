import 'package:flutter/material.dart';
import '../services/mock_storage.dart';
import '../models/prediction_record.dart';

class PredictionDetailScreen extends StatefulWidget {
  const PredictionDetailScreen({super.key});

  @override
  State<PredictionDetailScreen> createState() => _PredictionDetailScreenState();
}

class _PredictionDetailScreenState extends State<PredictionDetailScreen> {
  PredictionRecord? record;
  final _noteCtl = TextEditingController();

  void load(String id) {
    record = MockStorage.instance.getById(id);
    _noteCtl.text = record?.specialistNote ?? '';
    setState(() {});
  }

  void saveReview() {
    if (record == null) return;
    final updated = record!.copyWith(
      specialistNote: _noteCtl.text.trim(),
      status: ReviewStatus.reviewed,
    );
    MockStorage.instance.updateRecord(record!.id, updated);
    Navigator.pop(context);
  }

  @override
  void dispose() {
    _noteCtl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final id = ModalRoute.of(context)!.settings.arguments as String?;
    if (record == null && id != null) {
      load(id);
    }
    if (record == null) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    return Scaffold(
      appBar: AppBar(title: const Text('Chi tiết bản ghi')),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          children: [
            Text('Bệnh nhân: ${record!.patientName}', style: const TextStyle(fontSize: 18)),
            const SizedBox(height: 8),
            Text('Ngày tạo: ${record!.createdAt.toLocal()}'),
            const SizedBox(height: 12),
            Text('Thông số:'),
            ...record!.features.entries.map((e) => Text('${e.key}: ${e.value}')),
            const SizedBox(height: 12),
            Text('Kết quả dự đoán: ${record!.predictedResult ?? "Chưa có"}'),
            const SizedBox(height: 12),
            TextField(
              controller: _noteCtl,
              decoration: const InputDecoration(labelText: 'Ghi chú chuyên viên'),
              maxLines: 3,
            ),
            const SizedBox(height: 12),
            ElevatedButton(onPressed: saveReview, child: const Text('Lưu đánh giá')),
          ],
        ),
      ),
    );
  }
}

