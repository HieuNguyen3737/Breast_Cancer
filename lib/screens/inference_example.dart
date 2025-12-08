// lib/screens/inference_example.dart
// Demo page to pick image and show result using InferenceService with diagnostics

import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:flutter/services.dart' as flutter_services;
import '../services/inference_service.dart';

class InferenceExamplePage extends StatefulWidget {
  const InferenceExamplePage({super.key});

  @override
  State<InferenceExamplePage> createState() => _InferenceExamplePageState();
}

class _InferenceExamplePageState extends State<InferenceExamplePage> {
  final picker = ImagePicker();
  final svc = InferenceService();
  bool loaded = false;
  String resultText = '';
  File? _lastImage;
  Map<String, dynamic>? _lastResult;

  @override
  void initState() {
    super.initState();
    _initModels();
  }

  Future<void> _initModels() async {
    try {
      await svc.loadModels();
      setState(() => loaded = true);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Model load error: $e')),
        );
      }
    }
  }

  Future<void> _pickAndPredict() async {
    final picked = await picker.pickImage(source: ImageSource.gallery);
    if (picked == null) return;
    final file = File(picked.path);
    setState(() { resultText = 'Running inference...'; _lastImage = file; _lastResult = null; });
    try {
      final sw = DateTime.now();
      final res = await svc.predictFromFile(file);
      final dt = DateTime.now().difference(sw).inMilliseconds;
      res['inference_time_ms'] = dt;
      
      setState(() {
        _result = res;
        _isProcessing = false;
      });
    } catch (e) {
      setState(() {
        _result = {'error': e.toString()};
        _isProcessing = false;
      });
    }
  }

  Future<void> _runDiagnostics() async {
    if (_imageFile == null) return;
    
    setState(() {
      _isProcessing = true;
      _diagnostics = null;
    });

    try {
      final diagnostics = await svc.predictWithPreprocessingModes(_imageFile!);
      setState(() {
        _lastResult = res;
        resultText = 'Time: ${dt} ms';
      });
    } catch (e) {
      setState(() {
        _diagnostics = {'error': {'error': e.toString()}};
        _isProcessing = false;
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
  void dispose() {
    svc.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Inference demo')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(12.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            // Top action row
            Row(children: [
              Expanded(
                child: ElevatedButton(
                  onPressed: _pickAndPredict,
                  child: const Text('Pick image & Predict'),
                ),
              ),
              SizedBox(width: 8),
              Expanded(
                child: ElevatedButton(
                  onPressed: () async {
                    if (_lastImage == null) {
                      setState(() { resultText = 'Pick an image first for diagnostics'; });
                      return;
                    }
                    setState(() { resultText = 'Running diagnostics...'; _lastResult = null; });
                    try {
                      final diag = await svc.predictWithPreprocessingModes(_lastImage!);
                      setState(() {
                        _lastResult = {'diagnostics': diag};
                        resultText = 'Diagnostics complete';
                      });
                    } catch (e) {
                      setState(() { resultText = 'Diagnostics error: $e'; });
                    }
                  },
                  child: const Text('Run diagnostics'),
                ),
              ),
              SizedBox(width: 8),
              Expanded(
                child: ElevatedButton(
                  onPressed: (_lastResult != null && _lastResult!.containsKey('diagnostics'))
                      ? () {
                          final diag = _lastResult!['diagnostics'] as Map<String, dynamic>;
                          final sb = StringBuffer();
                          sb.writeln('Diagnostics for image:');
                          diag.forEach((mode, value) {
                            sb.writeln('\nMode: $mode');
                            if (value is Map<String, dynamic> && value.containsKey('error')) {
                              sb.writeln('  ERROR: ${value['error']}');
                            } else if (value is Map<String, dynamic>) {
                              sb.writeln('  label: ${value['label']}');
                              sb.writeln('  best_confidence: ${((value['best_confidence'] as double) * 100).toStringAsFixed(2)}%');
                              sb.writeln('  probs: ${(value['probs'] as List).map((p) => (p*100).toStringAsFixed(2)).join(', ')}');
                              sb.writeln('  probs_raw: ${(value['probs_raw'] as List).map((p) => p.toString()).join(', ')}');
                            } else {
                              sb.writeln('  unexpected value: $value');
                            }
                          });
                          final text = sb.toString();
                          flutter_services.Clipboard.setData(flutter_services.ClipboardData(text: text));
                          ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Diagnostics copied to clipboard')));
                        }
                      : null,
                  child: const Text('Copy diagnostics'),
                ),
              ),
            ]),
            const SizedBox(height: 12),
            // Image preview
            if (_lastImage != null) ...[
              Center(child: Image.file(_lastImage!, width: 220, height: 220, fit: BoxFit.cover)),
              const SizedBox(height: 8),
            ],
            // Diagnostics block
            if (_lastResult != null && _lastResult!.containsKey('diagnostics')) ...[
              const Text('Diagnostics results:', style: TextStyle(fontWeight: FontWeight.bold)),
              const SizedBox(height: 8),
              ...(_lastResult!['diagnostics'] as Map<String,dynamic>).entries.map((e) {
                final v = e.value as Map<String,dynamic>;
                if (v.containsKey('error')) return Text('${e.key}: ERROR ${v['error']}');
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 6.0),
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Text('${e.key}: label=${v['label']} best=${((v['best_confidence'] as double)*100).toStringAsFixed(1)}%'),
                    Text('probs: ${(v['probs'] as List).map((p)=> (p*100).toStringAsFixed(1)).join(' | ')}'),
                  ]),
                );
              }).toList(),
              const SizedBox(height: 8),
            ],
            // Result summary
            if (_lastResult != null && !_lastResult!.containsKey('diagnostics')) ...[
              Text('Label: ${_lastResult!['label']}', style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
              const SizedBox(height: 6),
              Text('Human label: ${_lastResult!['human_label'] ?? ''}'),
              const SizedBox(height: 6),
              Text('Best confidence: ${((_lastResult!['best_confidence'] as double) * 100).toStringAsFixed(1)} %'),
              const SizedBox(height: 8),
              const Text('Probs (softmax):', style: TextStyle(fontWeight: FontWeight.bold)),
              Text((_lastResult!['probs'] as List).map((p) => '${(p*100).toStringAsFixed(1)}%').toList().join(' | ')),
              const SizedBox(height: 6),
              const Text('Probs raw:', style: TextStyle(fontWeight: FontWeight.bold)),
              Text((_lastResult!['probs_raw'] as List).map((p) => p.toString()).toList().join(' | ')),
              const SizedBox(height: 8),
            ],
            Text(resultText),
          ],
        ),
      ),
    );
  }
}