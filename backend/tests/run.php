<?php

/** Dependency-free tests for the PHP API. Run: php backend/tests/run.php */

declare(strict_types=1);

require __DIR__ . '/../src/autoload.php';

use Readmission\App;
use Readmission\Config;
use Readmission\MlClient;
use Readmission\UpstreamException;
use Readmission\Validator;

final class FakeMl extends MlClient
{
    /** @var list<array{string, string, ?string}> */
    public array $calls = [];
    public ?UpstreamException $fail = null;

    public function __construct()
    {
    }

    public function request(string $method, string $path, ?string $jsonBody = null): array
    {
        $this->calls[] = [$method, $path, $jsonBody];
        if ($this->fail !== null) {
            throw $this->fail;
        }

        return [200, '{"status":"healthy"}'];
    }
}

$failures = 0;
$total = 0;
function check(string $name, mixed $expected, mixed $actual): void
{
    global $failures, $total;
    $total++;
    if ($expected === $actual) {
        echo "ok   $name\n";
        return;
    }
    $failures++;
    echo "FAIL $name\n     expected " . json_encode($expected) . "\n     actual   " . json_encode($actual) . "\n";
}

$origin = 'http://localhost:4200';
$ml = new FakeMl();
$app = new App(new Config('http://unused', 1, [$origin]), $ml);
$post = static fn (string $path, mixed $payload): array => $app->handle('POST', $path, json_encode($payload), $origin);
$good = ['age' => '[60-70)', 'gender' => 'Male', 'time_in_hospital' => 4, 'A1Cresult' => '>8'];

// Routing
check('unknown route', 404, $app->handle('GET', '/api/nope')[0]);
check('wrong method', 405, $app->handle('GET', '/api/predict')[0]);
check('health names the gateway', 'PHP ' . PHP_VERSION, json_decode($app->handle('GET', '/api/health')[2], true)['gateway']);

// CORS
$preflight = $app->handle('OPTIONS', '/api/predict', '', $origin);
check('preflight status', 204, $preflight[0]);
check('allowed origin echoed', $origin, $preflight[1]['Access-Control-Allow-Origin'] ?? null);
check('other origin refused', false, isset($app->handle('GET', '/api/health', '', 'http://evil.test')[1]['Access-Control-Allow-Origin']));
check('errors carry CORS headers', $origin, $post('/api/predict', [])[1]['Access-Control-Allow-Origin'] ?? null);

// Validation
$ml->calls = [];
check('malformed JSON', 400, $app->handle('POST', '/api/predict', '{oops')[0]);
check('missing patient', 422, $post('/api/predict', ['model' => 'lightgbm'])[0]);
check('empty patient', 422, $post('/api/predict', ['patient' => new stdClass()])[0]);
check('text in numeric field', 422, $post('/api/predict', ['patient' => ['time_in_hospital' => 'abc'] + $good])[0]);
check('null in numeric field', 422, $post('/api/predict', ['patient' => ['time_in_hospital' => null] + $good])[0]);
check('number out of range', 422, $post('/api/predict', ['patient' => ['time_in_hospital' => 15] + $good])[0]);
check('unknown choice', ['patient.gender'], array_keys(Validator::predict(['patient' => ['gender' => 'x'] + $good])));
check('unknown model', ['model'], array_keys(Validator::predict(['model' => 'gpt', 'patient' => $good])));
check('threshold out of range', ['threshold'], array_keys(Validator::predict(['threshold' => 1.5, 'patient' => $good])));
check('batch names the bad patient', ['patients[1].age'], array_keys(Validator::batch(['patients' => [$good, ['age' => '65']]])));
check('batch too large', 422, $post('/api/batch-predict', ['patients' => array_fill(0, Validator::MAX_BATCH + 1, $good)])[0]);
check('invalid requests never reach the model', [], $ml->calls);

// Forwarding
$payload = ['model' => 'catboost', 'mode' => 'unweighted', 'threshold' => 0.5, 'patient' => $good];
check('valid prediction', 200, $post('/api/predict', $payload)[0]);
check('body forwarded unchanged', ['POST', '/api/predict', json_encode($payload)], $ml->calls[0]);
check('empty batch allowed', 200, $post('/api/batch-predict', ['patients' => []])[0]);
$form = $good + [
    'number_inpatient' => 1, 'number_emergency' => 0, 'number_outpatient' => 0, 'num_lab_procedures' => 45,
    'num_medications' => 15, 'number_diagnoses' => 7, 'diag_1' => '250.00', 'insulin' => 'Up', 'change' => 'Ch',
    'diabetesMed' => 'Yes', 'discharge_disposition_id' => '1',
];
check('valid triage', 200, $post('/api/triage', ['patient' => $form])[0]);
check('triage names the missing field', ['patient.diag_1'], array_keys(Validator::triage(['patient' => ['diag_1' => ''] + $form])));
check('triage needs every field', 11, count(Validator::triage(['patient' => $good])));
check('triage checks ranges', ['patient.num_medications'], array_keys(Validator::triage(['patient' => ['num_medications' => 500] + $form])));
$ml->fail = new UpstreamException('down', 503);
check('model service down', [503, '{"error":"down"}'], [$post('/api/predict', $payload)[0], $post('/api/predict', $payload)[2]]);

echo "\n" . ($total - $failures) . "/$total passed\n";
exit($failures === 0 ? 0 : 1);
