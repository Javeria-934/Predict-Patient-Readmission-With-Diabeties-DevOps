import { Component, OnInit, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpClient } from '@angular/common/http';
import { Subscription } from 'rxjs';

export interface PatientData {
  gender: string;
  age: string;
  time_in_hospital: number;
  num_lab_procedures: number;
  num_procedures: number;
  num_medications: number;
  number_outpatient: number;
  number_emergency: number;
  number_inpatient: number;
  number_diagnoses: number;
  admission_type_id: string;
  discharge_disposition_id: string;
  admission_source_id: string;
  diag_1: string;
  diag_2: string;
  diag_3: string;
  max_glu_serum: string;
  A1Cresult: string;
  insulin: string;
  change: string;
  diabetesMed: string;
  race?: string;
  [key: string]: any;
}

export interface FeatureFactor {
  feature: string;
  label: string;
  impact: number;
  direction: string;
}

export interface TriageResult {
  score: number;
  result: 'low' | 'uncertain' | 'high';
  age_group: string;
  lower_cutoff: number;
  upper_cutoff: number;
  readmitted_in_similar_result: number;
  average_readmission_rate: number;
  top_factors: FeatureFactor[];
}

// The triage model uses exactly these fields, and its cutoffs need all of them
const TRIAGE_FIELDS = [
  'time_in_hospital', 'number_inpatient', 'number_emergency', 'number_outpatient', 'num_lab_procedures',
  'num_medications', 'number_diagnoses', 'diag_1', 'A1Cresult', 'insulin', 'change', 'diabetesMed',
  'age', 'gender', 'discharge_disposition_id'
];

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.scss'
})
export class App implements OnInit {
  // The Angular dev server (port 4200) calls the PHP API on 8080; otherwise the API shares the page's origin
  private readonly apiUrl = typeof window !== 'undefined' && window.location.port === '4200' 
    ? 'http://127.0.0.1:8080/api' 
    : '/api';

  // Navigation state
  readonly activeTab = signal<'assessment' | 'benchmarks' | 'batch'>('assessment');
  readonly isSystemReady = signal<boolean>(true);
  readonly isPredicting = signal<boolean>(false);
  readonly isRecalculating = signal<boolean>(false);
  readonly lastCalculatedAt = signal<string>('Initial Load');
  readonly errorMessage = signal<string | null>(null);

  // Hidden clinical engine defaults
  readonly selectedModel = signal<string>('lightgbm');
  readonly selectedMode = signal<string>('cost_sensitive');
  readonly threshold = signal<number>(0.50);

  // Form options (race removed)
  readonly ageCategories = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'];
  readonly a1cOptions = ['None', 'Norm', '>7', '>8'];
  readonly insulinOptions = ['No', 'Steady', 'Up', 'Down'];
  readonly gluOptions = ['None', 'Norm', '>200', '>300'];

  // Current Patient Form State (without race)
  readonly patient = signal<PatientData>({
    gender: 'Female',
    age: '[60-70)',
    time_in_hospital: 4,
    num_lab_procedures: 45,
    num_procedures: 1,
    num_medications: 15,
    number_outpatient: 0,
    number_emergency: 0,
    number_inpatient: 1,
    number_diagnoses: 7,
    admission_type_id: '1',
    discharge_disposition_id: '1',
    admission_source_id: '7',
    diag_1: '250.00',
    diag_2: '401',
    diag_3: '272',
    max_glu_serum: 'None',
    A1Cresult: '>8',
    insulin: 'Up',
    change: 'Ch',
    diabetesMed: 'Yes'
  });

  // Outputs
  readonly triage = signal<TriageResult | null>(null);
  private triageRequest?: Subscription;
  private triageTimer?: ReturnType<typeof setTimeout>;

  // The meter stops at 40%: higher scores are rare and would squeeze the cutoffs together
  readonly meterMax = 0.4;
  readonly resultText = {
    low: { name: 'Low risk', status: 'Unlikely to be readmitted within 30 days', action: 'Normal discharge.' },
    uncertain: { name: 'Uncertain', status: 'The model cannot say yes or no', action: 'A clinician should decide.' },
    high: { name: 'High risk', status: 'More likely than usual to be readmitted within 30 days', action: 'Arrange follow-up.' }
  };
  readonly dischargeOptions = [
    { code: '1', name: 'Home' },
    { code: '6', name: 'Home with home health service' },
    { code: '3', name: 'Skilled nursing facility' },
    { code: '22', name: 'Rehabilitation facility' },
    { code: '2', name: 'Another short-term hospital' },
    { code: '5', name: 'Another inpatient care institution' },
    { code: '4', name: 'Intermediate care facility' },
    { code: '23', name: 'Long-term care hospital' },
    { code: '7', name: 'Left against medical advice' },
    { code: '18', name: 'Not recorded' }
  ];
  
  // Example patients, used until the API sends its own
  readonly presets = signal<any[]>([
    {
      id: 'low',
      title: 'Low Risk',
      data: {
        gender: 'Female', age: '[40-50)', time_in_hospital: 1, num_lab_procedures: 32,
        num_procedures: 0, num_medications: 6, number_inpatient: 0, number_emergency: 0,
        number_outpatient: 0, number_diagnoses: 4, A1Cresult: 'Norm', insulin: 'No',
        change: 'No', diabetesMed: 'Yes', diag_1: '786', diag_2: '250.00', diag_3: '401'
      }
    },
    {
      id: 'uncertain',
      title: 'Uncertain',
      data: {
        gender: 'Female', age: '[70-80)', time_in_hospital: 4, num_lab_procedures: 45,
        num_procedures: 2, num_medications: 15, number_inpatient: 1, number_emergency: 0,
        number_outpatient: 0, number_diagnoses: 7, A1Cresult: 'Norm', insulin: 'Steady',
        change: 'No', diabetesMed: 'Yes', diag_1: '414', diag_2: '250.00', diag_3: '401'
      }
    },
    {
      id: 'high',
      title: 'High Risk',
      data: {
        gender: 'Male', age: '[60-70)', time_in_hospital: 7, num_lab_procedures: 58,
        num_procedures: 1, num_medications: 21, number_inpatient: 4, number_emergency: 2,
        number_outpatient: 1, number_diagnoses: 9, A1Cresult: '>8', insulin: 'Up',
        change: 'Ch', diabetesMed: 'Yes', diag_1: '428', diag_2: '250.02', diag_3: '401'
      }
    }
  ]);

  readonly benchmarks = signal<any[]>([]);
  readonly batchResults = signal<any | null>(null);

  constructor(private http: HttpClient) {}

  ngOnInit(): void {
    this.checkHealth();
    this.loadPresets();
    this.loadBenchmarks();
    this.runTriage();
  }

  checkHealth(): void {
    this.http.get<{ status: string }>(`${this.apiUrl}/health`).subscribe({
      next: (res) => {
        this.isSystemReady.set(res.status === 'healthy');
      },
      error: () => {
        this.isSystemReady.set(false);
        this.errorMessage.set('Clinical risk engine is initializing. Retrying connection...');
      }
    });
  }

  loadPresets(): void {
    this.http.get<any[]>(`${this.apiUrl}/presets`).subscribe({
      next: (data) => {
        // Keep the built-in example when the API does not send one with the same id.
        this.presets.update((current) =>
          current.map((preset) => data?.find((item) => item.id === preset.id) ?? preset)
        );
      },
      error: (err) => console.error('Failed loading presets:', err)
    });
  }

  loadBenchmarks(): void {
    this.http.get<any[]>(`${this.apiUrl}/benchmarks`).subscribe({
      next: (data) => {
        const sanitized = data.map((row: any) => {
          let clinicalName = row.Model || '';
          if (clinicalName.includes('LightGBM')) clinicalName = 'Primary Clinical Gradient Booster';
          else if (clinicalName.includes('CatBoost')) clinicalName = 'Symmetric Gradient Booster';
          else if (clinicalName.includes('XGBoost')) clinicalName = 'Standard Gradient Booster';
          else if (clinicalName.includes('Random Forest')) clinicalName = 'Randomized Decision Forest';
          else if (clinicalName.includes('Logistic Regression')) clinicalName = 'Multivariate Logistic Classifier';
          else if (clinicalName.includes('Neural Network') || clinicalName.includes('DNN')) clinicalName = 'Deep Neural Network';
          return { ...row, Model: clinicalName };
        });
        this.benchmarks.set(sanitized);
      },
      error: () => {
        // Fallback for static GitHub Pages hosting
        this.benchmarks.set([
          { Model: 'Primary Clinical Gradient Booster', Family: 'Advanced GBDT', Paper_Accuracy_Target: 0.89, 'Reached_Accuracy (Unweighted)': 0.8893, Accuracy_Delta: -0.0007, Paper_AUC_Ref: 0.667, Reached_AUC_ROC: 0.6897, PR_AUC: 0.2478, Positive_Recall: 0.0167, Positive_Precision: 0.6441, 'False_Negatives (FN)': 2233 },
          { Model: 'Standard Gradient Booster', Family: 'Paper Model', Paper_Accuracy_Target: 0.89, 'Reached_Accuracy (Unweighted)': 0.8889, Accuracy_Delta: -0.0011, Paper_AUC_Ref: 0.667, Reached_AUC_ROC: 0.6884, PR_AUC: 0.241, Positive_Recall: 0.011, Positive_Precision: 0.6098, 'False_Negatives (FN)': 2246 },
          { Model: 'Multivariate Logistic Classifier', Family: 'Paper Model', Paper_Accuracy_Target: 0.89, 'Reached_Accuracy (Unweighted)': 0.8886, Accuracy_Delta: -0.0014, Paper_AUC_Ref: 0.642, Reached_AUC_ROC: 0.682, PR_AUC: 0.2275, Positive_Recall: 0.0172, Positive_Precision: 0.527, 'False_Negatives (FN)': 2232 },
          { Model: 'Symmetric Gradient Booster', Family: 'Advanced GBDT', Paper_Accuracy_Target: 0.89, 'Reached_Accuracy (Unweighted)': 0.8886, Accuracy_Delta: -0.0014, Paper_AUC_Ref: 0.667, Reached_AUC_ROC: 0.6857, PR_AUC: 0.2384, Positive_Recall: 0.0079, Positive_Precision: 0.5625, 'False_Negatives (FN)': 2253 },
          { Model: 'Randomized Decision Forest', Family: 'Paper Model', Paper_Accuracy_Target: 0.89, 'Reached_Accuracy (Unweighted)': 0.8884, Accuracy_Delta: -0.0016, Paper_AUC_Ref: 0.63, Reached_AUC_ROC: 0.6836, PR_AUC: 0.2396, Positive_Recall: 0.0, Positive_Precision: 0.0, 'False_Negatives (FN)': 2271 },
          { Model: 'Deep Neural Network', Family: 'Paper Neural Net', Paper_Accuracy_Target: 0.84, 'Reached_Accuracy (Unweighted)': 0.8802, Accuracy_Delta: 0.0402, Paper_AUC_Ref: 0.579, Reached_AUC_ROC: 0.6519, PR_AUC: 0.2012, Positive_Recall: 0.0762, Positive_Precision: 0.3372, 'False_Negatives (FN)': 2098 }
        ]);
      }
    });
  }

  applyPreset(id: 'low' | 'uncertain' | 'high'): void {
    const sanitized = { ...this.presets().find((preset) => preset.id === id)?.data };
    delete sanitized.race; // Ensure race is not set
    this.patient.set({ ...this.patient(), discharge_disposition_id: '1', ...sanitized });
    this.runTriage();
  }

  updateField(field: keyof PatientData, value: any): void {
    let parsedValue = value;
    const numericFields = [
      'time_in_hospital',
      'number_inpatient',
      'number_emergency',
      'number_outpatient',
      'num_lab_procedures',
      'num_procedures',
      'num_medications',
      'number_diagnoses'
    ];
    if (numericFields.includes(field as string)) {
      const num = parseFloat(value);
      parsedValue = isNaN(num) ? 0 : num;
    }
    const updated = { ...this.patient(), [field]: parsedValue };
    this.patient.set(updated);
    // Update the meter shortly after the last change
    clearTimeout(this.triageTimer);
    this.triageTimer = setTimeout(() => this.runTriage(), 400);
  }

  runTriage(): void {
    clearTimeout(this.triageTimer);
    this.triageRequest?.unsubscribe(); // an older answer must not replace a newer one
    this.isPredicting.set(true);
    this.errorMessage.set(null);

    const form = this.patient();
    const patient = Object.fromEntries(TRIAGE_FIELDS.map(field => [field, form[field]]));

    this.triageRequest = this.http.post<TriageResult>(`${this.apiUrl}/triage`, { patient }).subscribe({
      next: (res) => {
        this.triage.set(res);
        this.isPredicting.set(false);
        this.isRecalculating.set(true);
        this.lastCalculatedAt.set(
          new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
        );
        setTimeout(() => this.isRecalculating.set(false), 600);
      },
      error: (err) => {
        // No score is shown: an estimate the model did not make would be misleading
        this.triage.set(null);
        this.isPredicting.set(false);
        if (typeof err.error?.error === 'string') {
          const details = Object.entries(err.error.details ?? {}).map(([field, problem]) => `${field.replace('patient.', '')} ${problem}`);
          this.errorMessage.set([err.error.error, ...details].join('. '));
        } else {
          this.errorMessage.set('The risk model cannot be reached, so no score is shown.');
        }
      }
    });
  }

  /** Position of a score on the meter, in percent of its width. */
  meterPosition(score: number): number {
    return Math.min(score / this.meterMax, 1) * 100;
  }

  /** Bar length relative to the strongest factor. */
  factorWidth(factor: FeatureFactor, all: FeatureFactor[]): number {
    return (Math.abs(factor.impact) / Math.max(...all.map(f => Math.abs(f.impact)), 1e-9)) * 100;
  }

  loadSampleBatch(): void {
    const sampleCohort = [
      {
        age: '[70-80)', gender: 'Female', time_in_hospital: 8, number_inpatient: 3,
        num_lab_procedures: 62, num_medications: 24, A1Cresult: '>8', insulin: 'Up', change: 'Ch', diabetesMed: 'Yes'
      },
      {
        age: '[40-50)', gender: 'Male', time_in_hospital: 2, number_inpatient: 0,
        num_lab_procedures: 25, num_medications: 6, A1Cresult: 'Norm', insulin: 'No', change: 'No', diabetesMed: 'No'
      },
      {
        age: '[60-70)', gender: 'Male', time_in_hospital: 5, number_inpatient: 1,
        num_lab_procedures: 48, num_medications: 18, A1Cresult: '>7', insulin: 'Steady', change: 'No', diabetesMed: 'Yes'
      },
      {
        age: '[80-90)', gender: 'Female', time_in_hospital: 11, number_inpatient: 4,
        num_lab_procedures: 75, num_medications: 31, A1Cresult: 'None', insulin: 'Down', change: 'Ch', diabetesMed: 'Yes'
      },
      {
        age: '[50-60)', gender: 'Female', time_in_hospital: 3, number_inpatient: 0,
        num_lab_procedures: 39, num_medications: 12, A1Cresult: 'Norm', insulin: 'No', change: 'No', diabetesMed: 'Yes'
      }
    ];

    this.http.post<any>(`${this.apiUrl}/batch-predict`, {
      model: this.selectedModel(),
      mode: this.selectedMode(),
      threshold: this.threshold(),
      patients: sampleCohort
    }).subscribe({
      next: (res) => this.batchResults.set(res),
      error: (err) => console.error('Batch screening failed:', err)
    });
  }
}
