import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../services/mock_storage.dart';
import '../services/inference_service.dart';

class PredictionResultScreen extends StatefulWidget {
  final File imageFile;
  final Map<String, dynamic> resultMap;

  const PredictionResultScreen({super.key, required this.imageFile, required this.resultMap});

  @override
  State<PredictionResultScreen> createState() => _PredictionResultScreenState();
}

class _PredictionResultScreenState extends State<PredictionResultScreen> {
  final _nameCtl = TextEditingController();
  bool _saving = false;
  Map<String, Map<String, dynamic>>? _diagnostics;
  bool _isRunningDiagnostics = false;

  @override
  void initState() {
    super.initState();
    _nameCtl.text = 'Bệnh nhân';
  }

  @override
  void dispose() {
    _nameCtl.dispose();
    super.dispose();
  }

  String _formatResult(Map<String, dynamic> r) {
    if (r.containsKey('error')) return 'Lỗi inference';

    // Prefer human-friendly label if present
    if (r.containsKey('human_label')) {
      final human = r['human_label'].toString();
      double? conf;
      if (r.containsKey('confidence')) conf = (r['confidence'] as num).toDouble();
      if (r.containsKey('best_confidence')) conf = (r['best_confidence'] as num).toDouble();
      if (conf != null) {
        return '$human • Độ tin cậy ${(conf * 100).toStringAsFixed(1)}%';
      }
      return human;
    }

    if (r.containsKey('probs')) {
      final probs = List<double>.from((r['probs'] as List).map((e) => (e as num).toDouble()));
      int arg = 0; double best = probs[0];
      for (int i = 1; i < probs.length; i++) {
        if (probs[i] > best) { best = probs[i]; arg = i; }
      }
      final labels = ['benign', 'malignant', 'normal'];
      final lbl = (arg < labels.length) ? labels[arg] : 'unknown';
      return '$lbl (${(best*100).toStringAsFixed(1)}%)';
    }
    if (r.containsKey('prob')) {
      final p = (r['prob'] as num).toDouble();
      final thr = (r['threshold'] as num?)?.toDouble() ?? 0.5;
      final decision = r['decision'] ?? (p >= thr ? 'Positive' : 'Negative');
      final human = decision == 'Positive'
          ? 'Có dấu hiệu nghi ngờ ác tính (Malignant)'
          : 'Không thấy dấu hiệu ác tính (Non-malignant)';
      return '$human • Độ tin cậy ${(p*100).toStringAsFixed(1)}%';
    }
    if (r.containsKey('label')) {
      return r['label'].toString();
    }
    return 'Không có kết quả rõ ràng';
  }

  String _getRecommendation(Map<String, dynamic> r) {
    if (r.containsKey('recommendation')) return r['recommendation'].toString();
    return '';
  }

  String _getDisclaimer(Map<String, dynamic> r) {
    if (r.containsKey('disclaimer')) return r['disclaimer'].toString();
    return 'Kết quả chỉ mang tính hỗ trợ, không thay thế chẩn đoán lâm sàng của bác sĩ.';
  }

  Future<void> _saveRecord() async {
    setState(() => _saving = true);
    final name = _nameCtl.text.trim().isEmpty ? 'Bệnh nhân' : _nameCtl.text.trim();
    final resStr = _formatResult(widget.resultMap);

    final features = <String, dynamic>{};
    features['inference'] = widget.resultMap;
    // Save image path so we can show it in details
    features['image_path'] = widget.imageFile.path;

    // Save into mock storage: save a human-friendly predictedResult
    MockStorage.instance.addRecord(patientName: name, features: features, predictedResult: resStr);

    await Future.delayed(const Duration(milliseconds: 300));
    setState(() => _saving = false);
    if (!mounted) return;
    Navigator.pop(context);
  }

  Future<void> _runDiagnostics() async {
    setState(() {
      _isRunningDiagnostics = true;
      _diagnostics = null;
    });

    try {
      final svc = InferenceService();
      await svc.loadModels();
      final diagnostics = await svc.predictWithPreprocessingModes(widget.imageFile);
      svc.close();
      
      setState(() {
        _diagnostics = diagnostics;
        _isRunningDiagnostics = false;
      });
    } catch (e) {
      setState(() {
        _diagnostics = {'error': {'error': e.toString()}};
        _isRunningDiagnostics = false;
      });
    }
  }

  Future<void> _copyDiagnostics() async {
    if (_diagnostics == null) return;
    
    final buffer = StringBuffer();
    buffer.writeln('Diagnostics results:');
    for (final entry in _diagnostics!.entries) {
      final mode = entry.key;
      final result = entry.value;
      
      if (result.containsKey('error')) {
        buffer.writeln('$mode: ERROR ${result['error']}');
      } else {
        final label = result['label'];
        final conf = result['best_confidence'];
        final probs = result['probs'];
        final probsRaw = result['probs_raw'];
        buffer.writeln('$mode: $label (conf: ${(conf * 100).toStringAsFixed(1)}%)');
        buffer.writeln('  probs: $probs');
        buffer.writeln('  probs_raw: $probsRaw');
      }
    }
    
    await Clipboard.setData(ClipboardData(text: buffer.toString()));
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Diagnostics copied to clipboard')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final resStr = _formatResult(widget.resultMap);
    final rec = _getRecommendation(widget.resultMap);
    final disc = _getDisclaimer(widget.resultMap);

    return Scaffold(
      appBar: AppBar(title: const Text('Kết quả dự đoán')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            AspectRatio(
              aspectRatio: 1,
              child: Image.file(widget.imageFile, fit: BoxFit.cover),
            ),
            const SizedBox(height: 12),
            Text('Kết luận:', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            Text(resStr, style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
            const SizedBox(height: 12),
            if (rec.isNotEmpty) ...[
              Text('Khuyến nghị:', style: Theme.of(context).textTheme.titleSmall),
              const SizedBox(height: 6),
              Text(rec),
              const SizedBox(height: 12),
            ],
            Text('Ghi chú an toàn:', style: Theme.of(context).textTheme.titleSmall),
            const SizedBox(height: 6),
            Text(disc, style: const TextStyle(fontStyle: FontStyle.italic)),
            const SizedBox(height: 12),
            const Text('Chi tiết (raw output):'),
            const SizedBox(height: 6),
            Text(widget.resultMap.toString()),
            const SizedBox(height: 12),
            TextField(
              controller: _nameCtl,
              decoration: const InputDecoration(labelText: 'Tên bệnh nhân'),
            ),
            const SizedBox(height: 12),
            ElevatedButton.icon(
              onPressed: _saving ? null : _saveRecord,
              icon: _saving ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2)) : const Icon(Icons.save),
              label: Text(_saving ? 'Đang lưu...' : 'Lưu kết quả'),
            ),
            const SizedBox(height: 12),
            const Divider(),
            const SizedBox(height: 12),
            Text('Diagnostics:', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _isRunningDiagnostics ? null : _runDiagnostics,
                    icon: _isRunningDiagnostics 
                      ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                      : const Icon(Icons.bug_report),
                    label: Text(_isRunningDiagnostics ? 'Running...' : 'Run Diagnostics'),
                  ),
                ),
                const SizedBox(width: 8),
                if (_diagnostics != null)
                  ElevatedButton.icon(
                    onPressed: _copyDiagnostics,
                    icon: const Icon(Icons.copy),
                    label: const Text('Copy'),
                  ),
              ],
            ),
            if (_diagnostics != null) ...[
              const SizedBox(height: 12),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text('Diagnostics Results:', 
                        style: Theme.of(context).textTheme.titleSmall),
                      const SizedBox(height: 8),
                      for (final entry in _diagnostics!.entries) ...[
                        Text('${entry.key}:', 
                          style: const TextStyle(fontWeight: FontWeight.bold)),
                        if (entry.value.containsKey('error'))
                          Text('  ERROR: ${entry.value['error']}', 
                            style: const TextStyle(color: Colors.red))
                        else ...[
                          Text('  Label: ${entry.value['label']}'),
                          Text('  Confidence: ${(entry.value['best_confidence'] * 100).toStringAsFixed(1)}%'),
                          Text('  Probs: ${entry.value['probs']}'),
                        ],
                        const SizedBox(height: 8),
                      ],
                    ],
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
