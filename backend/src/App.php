<?php

declare(strict_types=1);

namespace Readmission;

/** Routes API requests: validates them, then forwards them to the model service. */
final class App
{
    private const ROUTES = [
        '/api/health' => 'GET',
        '/api/presets' => 'GET',
        '/api/benchmarks' => 'GET',
        '/api/predict' => 'POST',
        '/api/triage' => 'POST',
        '/api/batch-predict' => 'POST',
    ];

    public function __construct(private readonly Config $config, private readonly MlClient $ml)
    {
    }

    /** @return array{0: int, 1: array<string, string>, 2: string} status, headers and body */
    public function handle(string $method, string $path, string $body = '', string $origin = ''): array
    {
        $headers = $this->corsHeaders($origin);
        $allowed = self::ROUTES[$path] ?? null;

        if ($allowed === null) {
            return $this->error(404, 'Not found', $headers);
        }
        if ($method === 'OPTIONS') {
            return [204, $headers, ''];
        }
        if ($method !== $allowed) {
            return $this->error(405, 'Method not allowed', $headers + ['Allow' => "$allowed, OPTIONS"]);
        }

        $forward = null;
        if ($method === 'POST') {
            $payload = json_decode($body, true);
            if (!is_array($payload)) {
                return $this->error(400, 'The request body must be a JSON object', $headers);
            }
            $problems = match ($path) {
                '/api/predict' => Validator::predict($payload),
                '/api/triage' => Validator::triage($payload),
                default => Validator::batch($payload),
            };
            if ($problems !== []) {
                return $this->error(422, 'Some values are not valid', $headers, ['details' => $problems]);
            }
            $forward = $body;
        }

        try {
            [$status, $response] = $this->ml->request($method, $path, $forward);
        } catch (UpstreamException $e) {
            return $this->error($e->getCode(), $e->getMessage(), $headers);
        }

        if ($path === '/api/health' && $status === 200) {
            $response = json_encode(
                ['gateway' => 'PHP ' . PHP_VERSION] + json_decode($response, true),
                JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES
            );
        }

        return [$status, $headers + ['Content-Type' => 'application/json'], $response];
    }

    /** @return array<string, string> */
    private function corsHeaders(string $origin): array
    {
        $headers = ['Vary' => 'Origin'];
        if ($origin !== '' && in_array($origin, $this->config->allowedOrigins, true)) {
            $headers += [
                'Access-Control-Allow-Origin' => $origin,
                'Access-Control-Allow-Methods' => 'GET, POST, OPTIONS',
                'Access-Control-Allow-Headers' => 'Content-Type',
                'Access-Control-Max-Age' => '600',
            ];
        }

        return $headers;
    }

    /**
     * @param array<string, string> $headers
     * @param array<string, mixed> $extra
     * @return array{0: int, 1: array<string, string>, 2: string}
     */
    private function error(int $status, string $message, array $headers, array $extra = []): array
    {
        $body = json_encode(['error' => $message] + $extra, JSON_THROW_ON_ERROR | JSON_UNESCAPED_SLASHES);

        return [$status, $headers + ['Content-Type' => 'application/json'], $body];
    }
}
