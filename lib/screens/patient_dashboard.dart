import 'package:flutter/material.dart';
import '../services/mock_storage.dart';
import '../models/prediction_record.dart';

class PatientDashboard extends StatefulWidget {
  const PatientDashboard({super.key});

  @override
  State<PatientDashboard> createState() => _PatientDashboardState();
}

class _PatientDashboardState extends State<PatientDashboard> {
  List<PredictionRecord> records = [];

  void load() {
    records = MockStorage.instance.getAll();
    setState(() {});
  }

  @override
  void initState() {
    super.initState();
    load();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Bệnh nhân'),
        actions: [
          IconButton(
            icon: const Icon(Icons.logout),
            onPressed: () => Navigator.pushReplacementNamed(context, '/'),
          )
        ],
      ),
      body: records.isEmpty
          ? const Center(child: Text('Chưa có đánh giá nào.'))
          : ListView.builder(
              itemCount: records.length,
              itemBuilder: (c, i) {
                final r = records[i];
                return ListTile(
                  title: Text(r.patientName),
                  subtitle: Text('${r.predictedResult ?? "Đang xử lý"} • ${r.status.name}'),
                  trailing: Text('${r.createdAt.toLocal()}'.split(' ')[0]),
                  onTap: () => Navigator.pushNamed(context, '/detail', arguments: r.id).then((_) => load()),
                );
              },
            ),
      floatingActionButton: FloatingActionButton(
        onPressed: () => Navigator.pushNamed(context, '/patient/form').then((_) => load()),
        child: const Icon(Icons.add),
        tooltip: 'Tạo đánh giá mới',
      ),
    );
  }
}

