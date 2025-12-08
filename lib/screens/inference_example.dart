// lib/screens/inference_example.dart
// Demo page to pick image and show result using InferenceService with diagnostics

import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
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
  File? _imageFile;
  Map<String, dynamic>? _result;
  Map<String, Map<String, dynamic>>? _diagnostics;
  bool _isProcessing = false;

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
    
    setState(() {
      _imageFile = file;
      _isProcessing = true;
      _result = null;
      _diagnostics = null;
    });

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
        _diagnostics = diagnostics;
        _isProcessing = false;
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
      appBar: AppBar(title: const Text('Inference Demo')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            if (!loaded) 
              const Center(child: CircularProgressIndicator())
            else ...[
              ElevatedButton.icon(
                onPressed: _isProcessing ? null : _pickAndPredict,
                icon: const Icon(Icons.image),
                label: const Text('Pick Image & Predict'),
              ),
              const SizedBox(height: 12),
              if (_imageFile != null) ...[
                AspectRatio(
                  aspectRatio: 1,
                  child: Image.file(_imageFile!, fit: BoxFit.cover),
                ),
                const SizedBox(height: 12),
              ],
              if (_isProcessing)
                const Center(child: CircularProgressIndicator())
              else if (_result != null) ...[
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('Result:', style: Theme.of(context).textTheme.titleMedium),
                        const SizedBox(height: 8),
                        if (_result!.containsKey('error'))
                          Text('Error: ${_result!['error']}', 
                            style: const TextStyle(color: Colors.red))
                        else ...[
                          Text('Label: ${_result!['label']}', 
                            style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
                          Text('Confidence: ${(_result!['best_confidence'] * 100).toStringAsFixed(1)}%'),
                          const SizedBox(height: 8),
                          Text('Probabilities: ${_result!['probs']}'),
                          Text('Raw outputs: ${_result!['probs_raw']}'),
                          if (_result!.containsKey('inference_time_ms'))
                            Text('Time: ${_result!['inference_time_ms']} ms'),
                        ],
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    Expanded(
                      child: ElevatedButton.icon(
                        onPressed: _runDiagnostics,
                        icon: const Icon(Icons.bug_report),
                        label: const Text('Run Diagnostics'),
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
              ],
              if (_diagnostics != null) ...[
                const SizedBox(height: 12),
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('Diagnostics Results:', 
                          style: Theme.of(context).textTheme.titleMedium),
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
                            Text('  Raw: ${entry.value['probs_raw']}'),
                          ],
                          const SizedBox(height: 8),
                        ],
                      ],
                    ),
                  ),
                ),
              ],
            ],
          ],
        ),
      ),
    );
  }
}