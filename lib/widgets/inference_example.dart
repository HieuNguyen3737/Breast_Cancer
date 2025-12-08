import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../tflite/inference_service.dart';

/// InferenceExample widget demonstrates the two-model TFLite workflow
/// 
/// Features:
/// - Pick image from gallery or camera
/// - Run inference using InferenceService
/// - Display predicted label and probabilities
/// - Show timing information for performance analysis
class InferenceExample extends StatefulWidget {
  const InferenceExample({super.key});

  @override
  State<InferenceExample> createState() => _InferenceExampleState();
}

class _InferenceExampleState extends State<InferenceExample> {
  final InferenceService _inferenceService = InferenceService(numThreads: 4);
  final ImagePicker _picker = ImagePicker();
  
  File? _selectedImage;
  Map<String, dynamic>? _predictionResult;
  bool _isLoading = false;
  String? _errorMessage;
  
  @override
  void initState() {
    super.initState();
    _loadModels();
  }
  
  /// Load TFLite models on widget initialization
  Future<void> _loadModels() async {
    try {
      setState(() {
        _isLoading = true;
        _errorMessage = null;
      });
      
      await _inferenceService.loadModels();
      
      if (mounted) {
        setState(() {
          _isLoading = false;
        });
        
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Models loaded successfully!'),
            backgroundColor: Colors.green,
            duration: Duration(seconds: 2),
          ),
        );
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _isLoading = false;
          _errorMessage = 'Failed to load models. Please ensure TFLite files are in assets/models/ directory: $e';
        });
      }
    }
  }
  
  /// Pick image from gallery
  Future<void> _pickFromGallery() async {
    try {
      final XFile? image = await _picker.pickImage(
        source: ImageSource.gallery,
        maxWidth: 1024,
        maxHeight: 1024,
      );
      
      if (image != null) {
        setState(() {
          _selectedImage = File(image.path);
          _predictionResult = null;
          _errorMessage = null;
        });
        
        // Automatically run prediction after image selection
        _runPrediction();
      }
    } catch (e) {
      setState(() {
        _errorMessage = 'Failed to pick image: $e';
      });
    }
  }
  
  /// Pick image from camera
  Future<void> _pickFromCamera() async {
    try {
      final XFile? image = await _picker.pickImage(
        source: ImageSource.camera,
        maxWidth: 1024,
        maxHeight: 1024,
      );
      
      if (image != null) {
        setState(() {
          _selectedImage = File(image.path);
          _predictionResult = null;
          _errorMessage = null;
        });
        
        // Automatically run prediction after image selection
        _runPrediction();
      }
    } catch (e) {
      setState(() {
        _errorMessage = 'Failed to capture image: $e';
      });
    }
  }
  
  /// Run prediction on selected image
  Future<void> _runPrediction() async {
    if (_selectedImage == null) {
      setState(() {
        _errorMessage = 'Please select an image first';
      });
      return;
    }
    
    try {
      setState(() {
        _isLoading = true;
        _errorMessage = null;
        _predictionResult = null;
      });
      
      final result = await _inferenceService.predictFromFile(_selectedImage!);
      
      if (mounted) {
        setState(() {
          _isLoading = false;
          _predictionResult = result;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _isLoading = false;
          _errorMessage = 'Prediction failed. Please check image format and model files: $e';
        });
      }
    }
  }
  
  @override
  void dispose() {
    _inferenceService.close();
    super.dispose();
  }
  
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Two-Model Inference Demo'),
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Instructions card
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Two-Model TFLite Workflow',
                      style: Theme.of(context).textTheme.titleLarge,
                    ),
                    const SizedBox(height: 8),
                    const Text(
                      'This demo uses a two-stage inference pipeline:\n'
                      '1. MobileNetV3 extracts 128-D embedding\n'
                      '2. MLP classifier outputs 3-class prediction\n\n'
                      'Select an image to start prediction.',
                      style: TextStyle(fontSize: 14),
                    ),
                  ],
                ),
              ),
            ),
            
            const SizedBox(height: 16),
            
            // Image picker buttons
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _isLoading ? null : _pickFromGallery,
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Gallery'),
                    style: ElevatedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                    ),
                  ),
                ),
                const SizedBox(width: 16),
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _isLoading ? null : _pickFromCamera,
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('Camera'),
                    style: ElevatedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                    ),
                  ),
                ),
              ],
            ),
            
            const SizedBox(height: 16),
            
            // Loading indicator
            if (_isLoading)
              const Center(
                child: Padding(
                  padding: EdgeInsets.all(32.0),
                  child: Column(
                    children: [
                      CircularProgressIndicator(),
                      SizedBox(height: 16),
                      Text('Processing...'),
                    ],
                  ),
                ),
              ),
            
            // Error message
            if (_errorMessage != null)
              Card(
                color: Colors.red.shade50,
                child: Padding(
                  padding: const EdgeInsets.all(16.0),
                  child: Row(
                    children: [
                      const Icon(Icons.error, color: Colors.red),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          _errorMessage!,
                          style: const TextStyle(color: Colors.red),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            
            // Selected image preview
            if (_selectedImage != null && !_isLoading)
              Card(
                child: Column(
                  children: [
                    const Padding(
                      padding: EdgeInsets.all(8.0),
                      child: Text(
                        'Selected Image',
                        style: TextStyle(fontWeight: FontWeight.bold),
                      ),
                    ),
                    ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.file(
                        _selectedImage!,
                        height: 300,
                        fit: BoxFit.contain,
                      ),
                    ),
                    const SizedBox(height: 8),
                  ],
                ),
              ),
            
            const SizedBox(height: 16),
            
            // Prediction results
            if (_predictionResult != null)
              Card(
                color: Colors.green.shade50,
                child: Padding(
                  padding: const EdgeInsets.all(16.0),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Prediction Results',
                        style: Theme.of(context).textTheme.titleLarge,
                      ),
                      const Divider(),
                      
                      // Predicted label
                      Row(
                        children: [
                          const Icon(Icons.label, color: Colors.green),
                          const SizedBox(width: 8),
                          Text(
                            'Label: ${_predictionResult!['label']}',
                            style: const TextStyle(
                              fontSize: 18,
                              fontWeight: FontWeight.bold,
                            ),
                          ),
                        ],
                      ),
                      
                      const SizedBox(height: 12),
                      
                      // Confidence
                      Text(
                        'Confidence: ${(_predictionResult!['confidence'] * 100).toStringAsFixed(2)}%',
                        style: const TextStyle(fontSize: 16),
                      ),
                      
                      const SizedBox(height: 16),
                      
                      // Class probabilities
                      const Text(
                        'Class Probabilities:',
                        style: TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 8),
                      
                      ..._buildProbabilityBars(),
                      
                      const SizedBox(height: 16),
                      
                      // Timing information
                      const Text(
                        'Performance:',
                        style: TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 8),
                      
                      _buildTimingRow(
                        'Preprocessing',
                        _predictionResult!['preprocessing_time_ms'],
                      ),
                      _buildTimingRow(
                        'Embedding Extraction',
                        _predictionResult!['embedding_time_ms'],
                      ),
                      _buildTimingRow(
                        'Classification',
                        _predictionResult!['classification_time_ms'],
                      ),
                      const Divider(),
                      _buildTimingRow(
                        'Total Inference',
                        _predictionResult!['total_time_ms'],
                        isBold: true,
                      ),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
  
  /// Build probability bars for each class
  List<Widget> _buildProbabilityBars() {
    final probabilities = _predictionResult!['probabilities'] as List<double>;
    final labels = _inferenceService.labels;
    
    return List.generate(probabilities.length, (index) {
      final label = index < labels.length ? labels[index] : 'Class $index';
      final probability = probabilities[index];
      
      return Padding(
        padding: const EdgeInsets.symmetric(vertical: 4.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text(label),
                Text('${(probability * 100).toStringAsFixed(2)}%'),
              ],
            ),
            const SizedBox(height: 4),
            LinearProgressIndicator(
              value: probability,
              backgroundColor: Colors.grey.shade300,
              valueColor: AlwaysStoppedAnimation<Color>(
                _getColorForProbability(probability),
              ),
              minHeight: 8,
            ),
          ],
        ),
      );
    });
  }
  
  /// Build timing information row
  Widget _buildTimingRow(String label, int milliseconds, {bool isBold = false}) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2.0),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(
            label,
            style: TextStyle(
              fontWeight: isBold ? FontWeight.bold : FontWeight.normal,
            ),
          ),
          Text(
            '$milliseconds ms',
            style: TextStyle(
              fontWeight: isBold ? FontWeight.bold : FontWeight.normal,
            ),
          ),
        ],
      ),
    );
  }
  
  /// Get color based on probability value
  Color _getColorForProbability(double probability) {
    if (probability > 0.7) {
      return Colors.green;
    } else if (probability > 0.4) {
      return Colors.orange;
    } else {
      return Colors.red;
    }
  }
}
