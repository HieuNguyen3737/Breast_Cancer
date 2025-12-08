import 'package:flutter/material.dart';
import '../services/mock_storage.dart';
import '../models/prediction_record.dart';
import 'dart:io';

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

  Widget _buildInferenceSection(Map<String, dynamic> features) {
    final inference = features['inference'];
    if (inference == null || inference is! Map) return const SizedBox.shrink();

    String humanLabel = inference['human_label']?.toString() ?? inference['label']?.toString() ?? '';
    double? conf;
    if (inference.containsKey('confidence')) conf = (inference['confidence'] as num).toDouble();
    if (inference.containsKey('best_confidence')) conf = (inference['best_confidence'] as num).toDouble();
    if (inference.containsKey('prob') && conf == null) conf = (inference['prob'] as num).toDouble();
    final rec = inference['recommendation']?.toString() ?? '';
    final disc = inference['disclaimer']?.toString() ?? '';

    Color severityColor = Colors.grey;
    String severity = '';
    if (conf != null) {
      if (conf >= 0.75) {
        severity = 'Cao';
        severityColor = Colors.red;
      } else if (conf >= 0.4) {
        severity = 'Trung bình';
        severityColor = Colors.orange;
      } else {
        severity = 'Thấp';
        severityColor = Colors.green;
      }
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Card(
          elevation: 2,
          child: Padding(
            padding: const EdgeInsets.all(12.0),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Expanded(child: Text(humanLabel, style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold))),
                    if (conf != null) ...[
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
                        decoration: BoxDecoration(color: severityColor, borderRadius: BorderRadius.circular(6)),
                        child: Text('$severity • ${(conf*100).toStringAsFixed(0)}%', style: const TextStyle(color: Colors.white)),
                      )
                    ]
                  ],
                ),
                const SizedBox(height: 8),
                if (rec.isNotEmpty) ...[
                  Text('Khuyến nghị:', style: TextStyle(fontWeight: FontWeight.w600)),
                  const SizedBox(height: 4),
                  Text(rec),
                  const SizedBox(height: 8),
                ],
                if (disc.isNotEmpty) ...[
                  Text('Ghi chú:', style: TextStyle(fontWeight: FontWeight.w600)),
                  const SizedBox(height: 4),
                  Text(disc, style: const TextStyle(fontStyle: FontStyle.italic)),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        ExpansionTile(
          title: const Text('Raw output (chi tiết)'),
          children: [
            Padding(
              padding: const EdgeInsets.all(8.0),
              child: Text(inference.toString()),
            )
          ],
        )
      ],
    );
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

    final features = record!.features;
    final imgPath = features['image_path'] as String?;

    return Scaffold(
      appBar: AppBar(title: const Text('Chi tiết bản ghi')),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: ListView(
          children: [
            if (imgPath != null && imgPath.isNotEmpty) ...[
              ClipRRect(
                borderRadius: BorderRadius.circular(8),
                child: Image.file(File(imgPath), height: 240, fit: BoxFit.cover),
              ),
              const SizedBox(height: 12),
            ],
            Text('Bệnh nhân: ${record!.patientName}', style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w600)),
            const SizedBox(height: 8),
            Text('Ngày tạo: ${record!.createdAt.toLocal()}'),
            const SizedBox(height: 12),

            // Inference section
            _buildInferenceSection(features),

            const SizedBox(height: 12),
            Text('Thông số và metadata:', style: const TextStyle(fontWeight: FontWeight.w600)),
            const SizedBox(height: 8),
            ...features.entries.where((e) => e.key != 'inference' && e.key != 'image_path').map((e) => Padding(
              padding: const EdgeInsets.symmetric(vertical: 2),
              child: Row(
                children: [
                  Expanded(child: Text(e.key, style: const TextStyle(fontWeight: FontWeight.w500))),
                  const SizedBox(width: 8),
                  Text(e.value.toString()),
                ],
              ),
            )),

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
