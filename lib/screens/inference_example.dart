// lib/widgets/inference_example.dart
// simple widget to pick image and show result using InferenceService

import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../services/inference_service.dart';

class InferenceExamplePage extends StatefulWidget {
  @override
  _InferenceExamplePageState createState() => _InferenceExamplePageState();
}

class _InferenceExamplePageState extends State<InferenceExamplePage> {
  final picker = ImagePicker();
  final svc = InferenceService();
  bool loaded = false;
  String resultText = '';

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
      setState(() => resultText = 'Model load error: $e');
    }
  }

  Future<void> _pickAndPredict() async {
    final picked = await picker.pickImage(source: ImageSource.gallery);
    if (picked == null) return;
    final file = File(picked.path);
    setState(() => resultText = 'Running inference...');
    try {
      final sw = DateTime.now();
      final res = await svc.predictFromFile(file);
      final dt = DateTime.now().difference(sw).inMilliseconds;
      setState(() {
        resultText = 'Label: ${res['label']}\nProbs: ${res['probs']}\nTime: ${dt} ms';
      });
    } catch (e) {
      setState(() => resultText = 'Inference error: $e');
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
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            if (!loaded) CircularProgressIndicator(),
            if (loaded)
              ElevatedButton(
                onPressed: _pickAndPredict,
                child: const Text('Pick image & Predict'),
              ),
            SizedBox(height: 20),
            Text(resultText),
          ],
        ),
      ),
    );
  }
}