import 'package:flutter/material.dart';

class RoleSelectionScreen extends StatelessWidget {
  const RoleSelectionScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Chọn vai trò')),
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            ElevatedButton.icon(
              icon: const Icon(Icons.person),
              label: const Text('Bệnh nhân'),
              onPressed: () => Navigator.pushReplacementNamed(context, '/patient'),
            ),
            const SizedBox(height: 16),
            ElevatedButton.icon(
              icon: const Icon(Icons.medical_services),
              label: const Text('Chuyên viên y khoa'),
              onPressed: () => Navigator.pushReplacementNamed(context, '/specialist'),
            ),
          ],
        ),
      ),
    );
  }
}

