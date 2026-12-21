<?php

declare(strict_types=1);

namespace Readmission;

/** Minimal JSON client for the Flask model service. Needs no PHP extensions. */
class MlClient
{
    public function __construct(private readonly string $baseUrl, private readonly int $timeoutSeconds)
    {
    }

    /**
     * @return array{0: int, 1: string} HTTP status and raw JSON body
     * @throws UpstreamException when the service is unreachable or does not answer with JSON
     */
    public function request(string $method, string $path, ?string $jsonBody = null): array
    {
        $http = [
            'method' => $method,
            'timeout' => $this->timeoutSeconds,
            'ignore_errors' => true,
            'follow_location' => 0,
            'header' => "Accept: application/json\r\nConnection: close\r\n",
        ];
        if ($jsonBody !== null) {
            $http['header'] .= "Content-Type: application/json\r\n";
            $http['content'] = $jsonBody;
        }

        $stream = @fopen($this->baseUrl . $path, 'rb', false, stream_context_create(['http' => $http]));
        if ($stream === false) {
            throw new UpstreamException('The model service is not reachable.', 503);
        }

        $body = stream_get_contents($stream);
        $meta = stream_get_meta_data($stream);
        fclose($stream);

        if ($meta['timed_out']) {
            throw new UpstreamException('The model service took too long to answer.', 504);
        }

        preg_match('#^HTTP/\S+\s+(\d{3})#', (string) ($meta['wrapper_data'][0] ?? ''), $match);
        if ($body === false || !isset($match[1]) || !json_validate($body)) {
            throw new UpstreamException('The model service returned an invalid response.', 502);
        }

        return [(int) $match[1], $body];
    }
}
