<?php

declare(strict_types=1);

namespace Readmission;

/**
 * Checks prediction requests before they reach the model service.
 *
 * The Flask service silently replaces unusable numbers with 0, which would
 * give a misleading risk score, so bad values are rejected here. Fields that
 * are left out are allowed: the model treats them as missing.
 */
final class Validator
{
    public const MAX_BATCH = 500;

    private const MODELS = ['lightgbm', 'catboost', 'xgboost', 'random_forest', 'logistic_regression'];
    private const MODES = ['unweighted', 'cost_sensitive'];

    /** Upper limits match the inputs in the Angular form. */
    private const NUMERIC_MAX = [
        'time_in_hospital' => 14,
        'num_lab_procedures' => 132,
        'num_procedures' => 6,
        'num_medications' => 81,
        'number_outpatient' => 42,
        'number_emergency' => 76,
        'number_inpatient' => 21,
        'number_diagnoses' => 16,
    ];

    /** Risk triage needs every form field: its cutoffs are wrong if any is left out. */
    private const TRIAGE_FIELDS = [
        'time_in_hospital', 'number_inpatient', 'number_emergency', 'number_outpatient', 'num_lab_procedures',
        'num_medications', 'number_diagnoses', 'diag_1', 'A1Cresult', 'insulin', 'change', 'diabetesMed',
        'age', 'gender', 'discharge_disposition_id',
    ];

    private const CHOICES = [
        'gender' => ['Male', 'Female', 'Unknown/Invalid'],
        'age' => ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)'],
        'A1Cresult' => ['None', 'Norm', '>7', '>8'],
        'max_glu_serum' => ['None', 'Norm', '>200', '>300'],
        'insulin' => ['No', 'Steady', 'Up', 'Down'],
        'change' => ['No', 'Ch'],
        'diabetesMed' => ['No', 'Yes'],
    ];

    /**
     * @param array<mixed> $payload
     * @return array<string, string> field => problem
     */
    public static function predict(array $payload): array
    {
        $errors = self::options($payload);
        $patient = $payload['patient'] ?? null;
        if (!self::isObject($patient)) {
            return $errors + ['patient' => 'is required and must be an object with at least one field'];
        }

        return $errors + self::patient($patient, 'patient');
    }

    /**
     * @param array<mixed> $payload
     * @return array<string, string>
     */
    public static function triage(array $payload): array
    {
        $patient = $payload['patient'] ?? null;
        if (!self::isObject($patient)) {
            return ['patient' => 'is required and must be an object with at least one field'];
        }
        $errors = self::patient($patient, 'patient');
        foreach (self::TRIAGE_FIELDS as $field) {
            if (in_array($patient[$field] ?? null, [null, ''], true)) {
                $errors["patient.$field"] = 'is required';
            }
        }

        return $errors;
    }

    /**
     * @param array<mixed> $payload
     * @return array<string, string>
     */
    public static function batch(array $payload): array
    {
        $errors = self::options($payload);
        $patients = $payload['patients'] ?? null;
        if (!is_array($patients) || !array_is_list($patients)) {
            return $errors + ['patients' => 'is required and must be a list'];
        }
        if (count($patients) > self::MAX_BATCH) {
            return $errors + ['patients' => 'must not contain more than ' . self::MAX_BATCH . ' patients'];
        }
        foreach ($patients as $i => $patient) {
            $errors += self::isObject($patient)
                ? self::patient($patient, "patients[$i]")
                : ["patients[$i]" => 'must be an object with at least one field'];
        }

        return $errors;
    }

    /**
     * @param array<mixed> $payload
     * @return array<string, string>
     */
    private static function options(array $payload): array
    {
        $errors = [];
        foreach (['model' => self::MODELS, 'mode' => self::MODES] as $field => $allowed) {
            if (array_key_exists($field, $payload) && !in_array($payload[$field], $allowed, true)) {
                $errors[$field] = 'must be one of: ' . implode(', ', $allowed);
            }
        }
        if (array_key_exists('threshold', $payload)) {
            $t = $payload['threshold'];
            if ((!is_int($t) && !is_float($t)) || $t < 0 || $t > 1) {
                $errors['threshold'] = 'must be a number from 0 to 1';
            }
        }

        return $errors;
    }

    /**
     * @param array<mixed> $patient
     * @return array<string, string>
     */
    private static function patient(array $patient, string $prefix): array
    {
        $errors = [];
        foreach ($patient as $field => $value) {
            $name = "$prefix.$field";
            if (isset(self::NUMERIC_MAX[$field])) {
                $max = self::NUMERIC_MAX[$field];
                if (!is_numeric($value) || $value < 0 || $value > $max) {
                    $errors[$name] = "must be a number from 0 to $max";
                }
            } elseif (isset(self::CHOICES[$field])) {
                if (!in_array($value, self::CHOICES[$field], true)) {
                    $errors[$name] = 'must be one of: ' . implode(', ', self::CHOICES[$field]);
                }
            } elseif (is_array($value)) {
                $errors[$name] = 'must be a single value';
            }
        }

        return $errors;
    }

    private static function isObject(mixed $value): bool
    {
        return is_array($value) && $value !== [] && !array_is_list($value);
    }
}
