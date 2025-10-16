// lib/services/mock_storage.dart
import 'package:uuid/uuid.dart';
import '../models/prediction_record.dart';

class MockStorage {
  MockStorage._private();
  static final MockStorage instance = MockStorage._private();

  final List<PredictionRecord> _records = [];
  final _uuid = const Uuid();

  List<PredictionRecord> getAll() => List.unmodifiable(_records);

  void addRecord({required String patientName, required Map<String, dynamic> features, String? predictedResult}) {
    final rec = PredictionRecord(
      id: _uuid.v4(),
      patientName: patientName,
      features: features,
      predictedResult: predictedResult,
    );
    _records.insert(0, rec);
  }

  void updateRecord(String id, PredictionRecord updated) {
    final idx = _records.indexWhere((r) => r.id == id);
    if (idx >= 0) _records[idx] = updated;
  }

  PredictionRecord? getById(String id) {
    for (final r in _records) {
      if (r.id == id) return r;
    }
    return null;
  }
}
