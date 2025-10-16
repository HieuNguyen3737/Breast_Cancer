enum ReviewStatus { pending, reviewed }

class PredictionRecord {
  final String id;
  final String patientName;
  final Map<String, dynamic> features;
  String? predictedResult;
  String? specialistNote;
  ReviewStatus status;
  final DateTime createdAt;

  PredictionRecord({
    required this.id,
    required this.patientName,
    required this.features,
    this.predictedResult,
    this.specialistNote,
    ReviewStatus? status,
    DateTime? createdAt,
  })  : status = status ?? ReviewStatus.pending,
        createdAt = createdAt ?? DateTime.now();

  PredictionRecord copyWith({
    String? predictedResult,
    String? specialistNote,
    ReviewStatus? status,
  }) {
    return PredictionRecord(
      id: id,
      patientName: patientName,
      features: Map<String, dynamic>.from(features),
      predictedResult: predictedResult ?? this.predictedResult,
      specialistNote: specialistNote ?? this.specialistNote,
      status: status ?? this.status,
      createdAt: createdAt,
    );
  }
}

