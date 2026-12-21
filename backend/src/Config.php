<?php

declare(strict_types=1);

namespace Readmission;

/** Runtime settings, read from environment variables. */
final class Config
{
    /** @param list<string> $allowedOrigins */
    public function __construct(
        public readonly string $mlServiceUrl,
        public readonly int $mlTimeoutSeconds,
        public readonly array $allowedOrigins,
    ) {
    }

    public static function fromEnv(): self
    {
        $origins = array_map('trim', explode(',', self::env(
            'CORS_ALLOWED_ORIGINS',
            'http://localhost:4200,http://127.0.0.1:4200'
        )));

        return new self(
            rtrim(self::env('ML_SERVICE_URL', 'http://127.0.0.1:5000'), '/'),
            max(1, (int) self::env('ML_TIMEOUT_SECONDS', '30')),
            array_values(array_filter($origins, static fn (string $o): bool => $o !== '')),
        );
    }

    private static function env(string $name, string $default): string
    {
        $value = getenv($name);

        return $value === false || $value === '' ? $default : $value;
    }
}
