import { loader } from 'fumadocs-core/source';
import {
	IconAppStack,
	IconArrowsConverge,
	IconBeverage,
	IconBolt,
	IconCloudSun,
	IconSphereHalf,
	IconBookOpen,
	IconBox,
	IconBoxArchive,
	IconBrightnessIncrease,
	IconBug,
	IconCamera,
	IconCircleDots,
	IconClipboardCheck,
	IconCodeEditor,
	IconColorPalette,
	IconComputerDownload,
	IconConnect,
	IconConnections,
	IconCrosshairs,
	IconEye,
	IconFeather,
	IconFlag,
	IconFolderContent,
	IconGear,
	IconGrid,
	IconHammer,
	IconHeart,
	IconImage,
	IconJelly,
	IconJoystickCross,
	IconKeyboard,
	IconLayers,
	IconLeaves,
	IconLocation,
	IconMonitor,
	IconMsgs,
	IconPaperPlane,
	IconPen,
	IconPress,
	IconRectLayoutGrid,
	IconRefresh,
	IconRocket,
	IconRulerPen,
	IconSlidersVertical,
	IconSparkle,
	IconSquarePointer,
	IconStackPlay,
	IconStepsIndicator,
	IconStorage,
	IconTree,
	IconUser,
	IconVideo,
	IconVrController,
	IconWindow,
	IconWrenchScrewdriver,
	IconCopies,
	IconEarth,
	IconShapes,
	IconHeadphones,
} from 'nucleo-glass';
import { createElement, type ComponentType } from 'react';
import { docs } from '@/.source/server';
import { inspectorOpenAPI } from '@/lib/openapi';
import { rustApiModel } from '@/lib/rust-api/load';
import { rustApiLoaderPlugin, rustApiSource } from '@/lib/rust-api/source';

type GlassIcon = ComponentType<{
	'aria-hidden': true;
	className: string;
	uniqueId?: string;
}>;

// Render icons to strings because the page tree crosses the server/client boundary.
const icons = {
	Cloud: IconCloudSun,
	Lightbulb: IconBolt,
	Moon: IconSphereHalf,
	Aperture: IconCamera,
	Binary: IconCodeEditor,
	Book: IconBookOpen,
	BookOpen: IconBookOpen,
	Box: IconBox,
	Boxes: IconAppStack,
	Braces: IconCodeEditor,
	Bug: IconBug,
	Cable: IconConnect,
	CircleDashed: IconCircleDots,
	Clapperboard: IconVideo,
	CodeEditor: IconCodeEditor,
	Combine: IconArrowsConverge,
	Computer: IconMonitor,
	Cpu: IconRulerPen,
	Crosshair: IconCrosshairs,
	Database: IconStorage,
	Download: IconComputerDownload,
	Droplet: IconJelly,
	Eye: IconEye,
	Film: IconStackPlay,
	Flag: IconFlag,
	FolderPlus: IconFolderContent,
	Footprints: IconStepsIndicator,
	Gamepad2: IconJoystickCross,
	Glasses: IconVrController,
	Hammer: IconHammer,
	Heart: IconHeart,
	Image: IconImage,
	JoystickCross: IconJoystickCross,
	Keyboard: IconKeyboard,
	Layers: IconLayers,
	LayoutGrid: IconRectLayoutGrid,
	Map: IconLocation,
	Merge: IconArrowsConverge,
	MessagesSquare: IconMsgs,
	MousePointerClick: IconSquarePointer,
	Package: IconBox,
	PackageCheck: IconClipboardCheck,
	PackageOpen: IconBoxArchive,
	PanelTop: IconWindow,
	PenTool: IconFeather,
	PencilRuler: IconPen,
	PersonStanding: IconUser,
	Rocket: IconRocket,
	Route: IconPaperPlane,
	RulerPen: IconRulerPen,
	Scan: IconGrid,
	Settings: IconGear,
	SlidersHorizontal: IconSlidersVertical,
	Sparkles: IconSparkle,
	SquareFunction: IconBolt,
	Stamp: IconPress,
	Storage: IconStorage,
	Sun: IconBrightnessIncrease,
	SwatchBook: IconColorPalette,
	Terminal: IconCodeEditor,
	TerminalSquare: IconCodeEditor,
	Trees: IconTree,
	Undo2: IconRefresh,
	Waves: IconBeverage,
	Wind: IconLeaves,
	Workflow: IconConnections,
	Wrench: IconWrenchScrewdriver,
	WrenchScrewdriver: IconWrenchScrewdriver,
	Copy: IconCopies,
	Earth: IconEarth,
	Shapes: IconShapes,
	Headphones: IconHeadphones,
} satisfies Record<string, GlassIcon>;

export const source = loader({
	source: {
		docs: docs.toFumadocsSource(),
		// Keep the OpenAPI schema as the source of truth. Fumadocs creates the
		// operation pages in memory when the site starts or builds.
		inspector: await inspectorOpenAPI.staticSource({
			baseDir: 'api/inspector',
			meta: true,
		}),
		// The Rust API pages are built from the model that
		// `scripts/generate-api-docs.sh` writes, the same way.
		rust: rustApiSource(rustApiModel),
	},
	baseUrl: '/docs',
	plugins: [inspectorOpenAPI.loaderPlugin(), rustApiLoaderPlugin()],
	icon(icon) {
		if (!icon) {
			return;
		}

		if (!(icon in icons)) return;

		const Icon = icons[icon as keyof typeof icons];
		return createElement(Icon, {
			'aria-hidden': true,
			className: 'be-glass-icon',
			uniqueId: `be-${icon.toLowerCase()}-`,
		});
	},
});
