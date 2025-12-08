import 'package:flutter/material.dart';
import 'screens/role_selection.dart';
import 'screens/patient_dashboard.dart';
import 'screens/specialist_dashboard.dart';
import 'screens/patient_form.dart';
import 'screens/prediction_detail.dart';
import 'widgets/inference_example.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Breast Cancer Prediction',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
        useMaterial3: true,
      ),
      initialRoute: '/',
      routes: {
        '/': (c) => const RoleSelectionScreen(),
        '/patient': (c) => const PatientDashboard(),
        '/specialist': (c) => const SpecialistDashboard(),
        '/patient/form': (c) => const PatientFormScreen(),
        '/detail': (c) => const PredictionDetailScreen(),
        '/inference-demo': (c) => const InferenceExample(),
      },
    );
  }
}
