using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const BindingFlags InstanceFields = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    /// <summary>Checks a compile-time condition; throws <see cref="InvalidOperationException"/> if false on the host.</summary>
    /// <param name="condition">The condition that must hold.</param>
    /// <param name="message">The diagnostic message used when <paramref name="condition"/> is false.</param>
    /// <remarks>
    /// <para>Result: exact (throws <see cref="InvalidOperationException"/> when <paramref name="condition"/> is false).</para>
    /// <para>Source: C++20 standard, [dcl.pre] (<c>static_assert</c>).</para>
    /// </remarks>
    [CudaName("static_assert")]
    public static void static_assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    /// <summary>Returns the UTF-8 bytes of the calling function's name (CUDA/C++ <c>__func__</c>).</summary>
    /// <param name="member">Supplied automatically by the compiler via <see cref="CallerMemberNameAttribute"/>.</param>
    /// <remarks>
    /// <para>Result: exact UTF-8 encoding of <paramref name="member"/> without a null terminator.</para>
    /// <para>Source: C++20 standard, [dcl.fct.def.general] (<c>__func__</c>).</para>
    /// </remarks>
    [CudaName("__func__")]
    public static ReadOnlySpan<byte> __func__([CallerMemberName] string member = "") =>
        Encoding.UTF8.GetBytes(member);

    /// <summary>Reports whether <typeparamref name="T"/> is a standard-layout type (<c>std::is_standard_layout_v&lt;T&gt;</c>).</summary>
    /// <typeparam name="T">The unmanaged type to inspect.</typeparam>
    /// <remarks>
    /// <para>Result: exact for unmanaged C# types (ignores internal <c>Alignment&lt;T&gt;</c> helper fields).</para>
    /// <para>Source: C++20 standard, [meta.unary.prop] and [class.prop].</para>
    /// </remarks>
    [CudaName("std::is_standard_layout_v")]
    public static bool is_standard_layout<T>()
        where T : unmanaged => IsStandardLayoutCore(typeof(T));

    /// <summary>Reports whether <typeparamref name="T"/> and <typeparamref name="TOther"/> are layout-compatible (<c>std::is_layout_compatible_v&lt;T, TOther&gt;</c>).</summary>
    /// <typeparam name="T">The first unmanaged type.</typeparam>
    /// <typeparam name="TOther">The second unmanaged type.</typeparam>
    /// <remarks>
    /// <para>Result: exact for unmanaged C# types (ignores internal <c>Alignment&lt;T&gt;</c> helper fields).</para>
    /// <para>Source: C++20 standard, [meta.rel] and [basic.types.general].</para>
    /// </remarks>
    [CudaName("std::is_layout_compatible_v")]
    public static bool is_layout_compatible<T, TOther>()
        where T : unmanaged
        where TOther : unmanaged => IsLayoutCompatibleCore(typeof(T), typeof(TOther));

    // What a struct without a Pack of its own reports, whatever its fields need.
    private static readonly int NoPack = PackOf(typeof(Alignment<byte>));

    private static readonly Type[] AlignedToTheirSize =
        [typeof(Int128), typeof(UInt128), typeof(Vector128<>), typeof(Vector256<>), typeof(Vector512<>)];

    // The alignment from __align__ and the fields, each field's limited by the struct's Pack. .NET's own doesn't know __align__.
    private static int AlignmentOf(Type type)
    {
        if (type.IsEnum)
        {
            return AlignmentOf(Enum.GetUnderlyingType(type));
        }

        if (type.IsPointer)
        {
            return nint.Size;
        }

        if (type.IsPrimitive || AlignedToTheirSize.Contains(type.IsGenericType ? type.GetGenericTypeDefinition() : type))
        {
            return RuntimeHelpers.SizeOf(type.TypeHandle);
        }

        int pack = PackOf(type);
        int fields = type.GetFields(InstanceFields).Aggregate(sizeof(byte), (largest, field) => Math.Max(largest, AlignmentOf(field.FieldType)));
        return Math.Max(
            pack == NoPack ? fields : Math.Min(fields, pack),
            type.GetCustomAttribute<CudaAlignAttribute>(inherit: false)?.Bytes ?? sizeof(byte));
    }

    private static int PackOf(Type type) =>
        (type.StructLayoutAttribute ?? throw new UnreachableException($"{type} is a struct, and every struct has a layout.")).Pack;

    private static bool IsAlignmentHelper(FieldInfo field) =>
        field.FieldType.IsGenericType && field.FieldType.GetGenericTypeDefinition() == typeof(Alignment<>);

    private static bool IsStandardLayoutCore(Type type)
    {
        if (type.IsPrimitive || type.IsEnum || type.IsPointer)
        {
            return true;
        }

        var fields = type.GetFields(InstanceFields).Where(field => !IsAlignmentHelper(field)).ToArray();
        if (fields.Length == 0)
        {
            return true;
        }

        var access = fields[0].Attributes & FieldAttributes.FieldAccessMask;
        foreach (var field in fields)
        {
            if ((field.Attributes & FieldAttributes.FieldAccessMask) != access || !IsStandardLayoutCore(field.FieldType))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsLayoutCompatibleCore(Type first, Type second)
    {
        if (first == second)
        {
            return true;
        }

        if (first.IsPrimitive || second.IsPrimitive || first.IsPointer || second.IsPointer)
        {
            return false;
        }

        if (first.IsEnum || second.IsEnum)
        {
            return first.IsEnum && second.IsEnum && Enum.GetUnderlyingType(first) == Enum.GetUnderlyingType(second);
        }

        // .NET's sizes differ where Pack, Size or the length of an inline array moves anything.
        if (!IsStandardLayoutCore(first) || !IsStandardLayoutCore(second)
            || AlignmentOf(first) != AlignmentOf(second)
            || RuntimeHelpers.SizeOf(first.TypeHandle) != RuntimeHelpers.SizeOf(second.TypeHandle))
        {
            return false;
        }

        var firstFields = first.GetFields(InstanceFields).Where(field => !IsAlignmentHelper(field)).ToArray();
        var secondFields = second.GetFields(InstanceFields).Where(field => !IsAlignmentHelper(field)).ToArray();
        if (firstFields.Length != secondFields.Length || first.IsExplicitLayout != second.IsExplicitLayout)
        {
            return false;
        }

        for (var i = 0; i < firstFields.Length; i++)
        {
            if (!IsLayoutCompatibleCore(firstFields[i].FieldType, secondFields[i].FieldType)
                || firstFields[i].IsDefined(typeof(CudaNoUniqueAddressAttribute)) != secondFields[i].IsDefined(typeof(CudaNoUniqueAddressAttribute)))
            {
                return false;
            }

            if (first.IsExplicitLayout
                && firstFields[i].GetCustomAttribute<FieldOffsetAttribute>(inherit: false)?.Value
                    != secondFields[i].GetCustomAttribute<FieldOffsetAttribute>(inherit: false)?.Value)
            {
                return false;
            }
        }

        return true;
    }
}
