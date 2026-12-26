import type { Snippets } from '../../scripts/snippets.ts';
import { brand } from '../brand.ts';
import { page, siteFooter, siteHeader } from './layout.ts';
import { agents } from './sections/agents.ts';
import { boundary } from './sections/boundary.ts';
import { closing, compare } from './sections/compare.ts';
import { hero } from './sections/hero.ts';
import { faults, zeroes } from './sections/proof.ts';
import { quickstartSection } from './sections/quickstart.ts';
import { modes, primitives } from './sections/run.ts';

export function landingPage(snippets: Snippets): string {
  return page({
    title: `${brand.name}: the ${brand.kind}`,
    description: brand.description,
    path: '/',
    bodyClass: 'is-landing',
    body: `${siteHeader({ docs: false })}
<main id="main">
${hero(snippets)}
${quickstartSection(snippets)}
${boundary()}
${zeroes()}
${faults()}
${modes(snippets)}
${agents()}
${primitives()}
${compare()}
${closing()}
</main>
${siteFooter()}`,
  });
}
