import 'package:flutter/material.dart';
import '../services/mock_storage.dart';
import '../models/prediction_record.dart';
class SpecialistDashboard extends StatefulWidget {
  const SpecialistDashboard({super.key});

  @override
  State<SpecialistDashboard> createState() => _SpecialistDashboardState();
}


class _SpecialistDashboardState extends State<SpecialistDashboard> {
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
        title: const Text('Chuyên viên y khoa'),
        actions: [
          IconButton(
            icon: const Icon(Icons.logout),
            onPressed: () => Navigator.pushReplacementNamed(context, '/'),
          )
        ],
      ),
      body: records.isEmpty
          ? const Center(child: Text('Chưa có bản ghi nào.'))
          : ListView.builder(
              itemCount: records.length,
              itemBuilder: (c, i) {
                final r = records[i];
                return ListTile(
                  leading: Icon(r.status == ReviewStatus.pending ? Icons.pending : Icons.check_circle),
                  title: Text(r.patientName),
                  subtitle: Text('${r.predictedResult ?? "Chưa dự đoán"} • ${r.status.name}'),
                  onTap: () async {
                    final id = r.id;
                    await Navigator.pushNamed(context, '/detail', arguments: id);
                    load();
                  },
                );
              },
            ),
    );
  }
}





